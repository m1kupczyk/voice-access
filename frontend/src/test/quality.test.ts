import { describe, expect, it } from "vitest";
import { accumulate, emptyStats, meterLevel, minRecordingSeconds, qualityHints, rmsDbfs } from "@/lib/quality";
import { pickMime, MIME_FALLBACKS, AUDIO_CONSTRAINTS } from "@/hooks/useRecorder";
import { isSequential, pinChecks, pinHint } from "@/lib/pinRules";
import { toCsv } from "@/lib/csv";
import type { PinPolicy, QualityHintThresholds } from "@/lib/types";

const T: QualityHintThresholds = { min_rms_dbfs: -45, clip_level: 0.99, max_clip_fraction: 0.001, min_seconds_challenge: 1.5, min_seconds_enroll: 20 };

const STRICT: PinPolicy = { min_length: 4, max_length: 8, reject_repeated: true, reject_sequential: true, reject_common: true };
const OPEN: PinPolicy = { ...STRICT, reject_repeated: false, reject_sequential: false, reject_common: false };

function sine(amp: number, n = 4800): Float32Array {
  return Float32Array.from({ length: n }, (_, i) => amp * Math.sin((2 * Math.PI * 220 * i) / 48000));
}

describe("too-short criterion", () => {
  const health = { quality_hints: T, min_enroll_speech_seconds: 15 };
  const ok = accumulate(emptyStats(), sine(0.3), T.clip_level);

  it("enrollment uses the server minimum, not the 20 s recommendation", () => {
    expect(minRecordingSeconds("enroll", health)).toBe(15);
    expect(minRecordingSeconds("challenge", health)).toBe(T.min_seconds_challenge);
  });

  it("a recording the server can accept is never flagged too short", () => {
    const min = minRecordingSeconds("enroll", health);
    // 18 s with all of it speech passes the server (>= 15 s of speech): no warning.
    expect(qualityHints(ok, 18, min, T)).toEqual([]);
    expect(qualityHints(ok, 15, min, T)).toEqual([]);
    // Under 15 s even pure speech is rejected by the server: warning.
    expect(qualityHints(ok, 14.9, min, T)).toEqual(["too_short"]);
  });
});

describe("quality hints", () => {
  it("a normal recording has no hints", () => {
    const s = accumulate(emptyStats(), sine(0.3), T.clip_level);
    expect(rmsDbfs(s)).toBeCloseTo(20 * Math.log10(0.3 / Math.SQRT2), 1);
    expect(qualityHints(s, 3, T.min_seconds_challenge, T)).toEqual([]);
  });

  it("flags too quiet, clipping and too short", () => {
    const quiet = accumulate(emptyStats(), sine(0.005), T.clip_level);
    expect(qualityHints(quiet, 3, T.min_seconds_challenge, T)).toEqual(["too_quiet"]);
    const loud = accumulate(emptyStats(), sine(1.2).map((v) => Math.max(-1, Math.min(1, v))), T.clip_level);
    expect(qualityHints(loud, 3, T.min_seconds_challenge, T)).toEqual(["clipping"]);
    const ok = accumulate(emptyStats(), sine(0.3), T.clip_level);
    expect(qualityHints(ok, 10, T.min_seconds_enroll, T)).toEqual(["too_short"]);
    expect(qualityHints(ok, 25, T.min_seconds_enroll, T)).toEqual([]);
  });

  it("silence counts as too quiet; empty stats only check length", () => {
    const silent = accumulate(emptyStats(), new Float32Array(1000), T.clip_level);
    expect(rmsDbfs(silent)).toBe(-Infinity);
    expect(qualityHints(silent, 3, 1.5, T)).toContain("too_quiet");
    expect(qualityHints(emptyStats(), 0.5, 1.5, T)).toEqual(["too_short"]);
  });

  it("thresholds come from the caller (served by /health)", () => {
    const s = accumulate(emptyStats(), sine(0.02), T.clip_level);
    expect(qualityHints(s, 3, 1.5, { ...T, min_rms_dbfs: -30 })).toEqual(["too_quiet"]);
    expect(qualityHints(s, 3, 1.5, { ...T, min_rms_dbfs: -60 })).toEqual([]);
  });

  it("meter level is bounded", () => {
    expect(meterLevel(new Float32Array(10))).toBe(0);
    expect(meterLevel(Float32Array.from({ length: 10 }, () => 1))).toBe(1);
    const mid = meterLevel(sine(0.1));
    expect(mid).toBeGreaterThan(0);
    expect(mid).toBeLessThan(1);
  });
});

describe("recorder settings", () => {
  it("keeps the stage 6 capture constraints and mime order", () => {
    expect(AUDIO_CONSTRAINTS).toEqual({ channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false });
    expect(MIME_FALLBACKS).toEqual(["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", "audio/webm"]);
    expect(pickMime((t) => t === "audio/mp4" || t === "audio/webm")).toBe("audio/mp4");
    expect(pickMime(() => false)).toBe("");
  });
});

describe("PIN rule preview and CSV", () => {
  it("mirrors the server's repeated and sequential rules", () => {
    expect(isSequential("1234")).toBe(true);
    expect(isSequential("98765")).toBe(true);
    expect(isSequential("1357")).toBe(false);
    const bad = pinChecks("1111", STRICT);
    expect(bad.find((c) => c.id === "repeated")?.ok).toBe(false);
    expect(pinChecks("1234", STRICT).find((c) => c.id === "sequential")?.ok).toBe(false);
    expect(pinChecks("582947", STRICT).every((c) => c.ok)).toBe(true);
    expect(pinChecks("123", STRICT).find((c) => c.id === "length")?.ok).toBe(false);
    expect(pinHint(STRICT)).toBe("Unikaj powtórzeń (111111), sekwencji (123456) i popularnych PIN-ów.");
  });

  it("shows and checks only the rules enabled on the server", () => {
    for (const pin of ["1111", "1234", "2580"]) {
      const checks = pinChecks(pin, OPEN);
      expect(checks.map((c) => c.id)).toEqual(["digits", "length"]);
      expect(checks.every((c) => c.ok)).toBe(true);
    }
    expect(pinChecks("123", OPEN).find((c) => c.id === "length")?.ok).toBe(false);
    expect(pinHint(OPEN)).toBeNull();
    expect(pinHint({ ...OPEN, reject_common: true })).toBe("Unikaj popularnych PIN-ów.");
  });

  it("quotes CSV cells when needed", () => {
    expect(toCsv(["a", "b"], [{ a: 'x,"y"', b: null }, { a: 1, b: "z" }])).toBe('a,b\r\n"x,""y""",\r\n1,z\r\n');
  });
});
