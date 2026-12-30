import { useCallback, useEffect, useRef, useState } from "react";
import { accumulate, emptyStats, meterLevel, qualityHints, type LevelStats, type QualityHint } from "@/lib/quality";
import type { QualityHintThresholds } from "@/lib/types";

/** Same capture settings as the stage 6 page: raw signal, no browser DSP, mono. */
export const AUDIO_CONSTRAINTS: MediaTrackConstraints = {
  channelCount: 1,
  echoCancellation: false,
  noiseSuppression: false,
  autoGainControl: false,
};

/** MediaRecorder formats in order of preference (all decodable by the server via ffmpeg). */
export const MIME_FALLBACKS = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", "audio/webm"];

export function pickMime(isSupported: (t: string) => boolean): string {
  return MIME_FALLBACKS.find((t) => isSupported(t)) ?? "";
}

const ANALYSER_FFT = 2048;
const TIMER_MS = 200;

export type RecorderStatus = "idle" | "requesting" | "recording" | "stopping" | "error";

export interface Recording {
  blob: Blob;
  seconds: number;
  hints: QualityHint[];
  /** performance.now() at the click on "record" and at the end of the recording (statistics only). */
  clickedAt: number;
  stoppedAt: number;
}

export interface RecorderOptions {
  bitsPerSecond: number;
  thresholds: QualityHintThresholds;
  minSeconds: number;
  /** Called on every animation frame while recording with the latest samples and level 0..1. */
  onFrame?: (samples: Float32Array, level: number) => void;
}

export function micErrorMessage(err: unknown): string {
  const name = err instanceof DOMException ? err.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "Brak zgody na użycie mikrofonu. Zezwól na dostęp w ustawieniach przeglądarki.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "Nie znaleziono mikrofonu.";
  if (name === "NotReadableError") return "Mikrofon jest zajęty przez inną aplikację.";
  return "Nie udało się uruchomić nagrywania.";
}

interface Session {
  stream: MediaStream;
  ctx: AudioContext;
  recorder: MediaRecorder;
  chunks: Blob[];
  stats: LevelStats;
  clickedAt: number;
  startedAt: number;
  raf: number;
  timer: number;
  cancelled: boolean;
}

export function useRecorder(opts: RecorderOptions) {
  const [status, setStatus] = useState<RecorderStatus>("idle");
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const session = useRef<Session | null>(null);
  const optsRef = useRef(opts);
  useEffect(() => {
    optsRef.current = opts;
  });

  const teardown = useCallback(() => {
    const s = session.current;
    if (!s) return;
    cancelAnimationFrame(s.raf);
    window.clearInterval(s.timer);
    s.stream.getTracks().forEach((t) => t.stop());
    void s.ctx.close().catch(() => undefined);
    session.current = null;
  }, []);

  useEffect(
    () => () => {
      const s = session.current;
      if (s) {
        s.cancelled = true;
        if (s.recorder.state !== "inactive") s.recorder.stop();
      }
      teardown();
    },
    [teardown],
  );

  const start = useCallback(async () => {
    if (session.current) return;
    const clickedAt = performance.now();
    setError(null);
    setElapsed(0);
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setStatus("error");
      setError("Ta przeglądarka nie udostępnia mikrofonu (wymagane https lub localhost).");
      return;
    }
    setStatus("requesting");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: AUDIO_CONSTRAINTS });
    } catch (e) {
      setStatus("error");
      setError(micErrorMessage(e));
      return;
    }
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = ANALYSER_FFT;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const mime = pickMime((t) => MediaRecorder.isTypeSupported(t));
    const recorder = new MediaRecorder(stream, {
      audioBitsPerSecond: optsRef.current.bitsPerSecond,
      ...(mime ? { mimeType: mime } : {}),
    });
    const s: Session = { stream, ctx, recorder, chunks: [], stats: emptyStats(), clickedAt, startedAt: performance.now(), raf: 0, timer: 0, cancelled: false };
    recorder.ondataavailable = (e) => {
      if (e.data.size) s.chunks.push(e.data);
    };
    const buf = new Float32Array(analyser.fftSize);
    const frame = () => {
      analyser.getFloatTimeDomainData(buf);
      accumulate(s.stats, buf, optsRef.current.thresholds.clip_level);
      optsRef.current.onFrame?.(buf, meterLevel(buf));
      s.raf = requestAnimationFrame(frame);
    };
    s.raf = requestAnimationFrame(frame);
    s.timer = window.setInterval(() => setElapsed((performance.now() - s.startedAt) / 1000), TIMER_MS);
    session.current = s;
    recorder.start();
    setStatus("recording");
  }, []);

  /** Stops and returns the recording with client-side quality hints (advice only). */
  const stop = useCallback(async (): Promise<Recording | null> => {
    const s = session.current;
    if (!s || s.recorder.state === "inactive") return null;
    setStatus("stopping");
    const stoppedAt = performance.now();
    const seconds = (stoppedAt - s.startedAt) / 1000;
    const blob = await new Promise<Blob>((resolve) => {
      s.recorder.onstop = () => resolve(new Blob(s.chunks, { type: s.recorder.mimeType }));
      s.recorder.stop();
    });
    teardown();
    setElapsed(seconds);
    setStatus("idle");
    const o = optsRef.current;
    return { blob, seconds, hints: qualityHints(s.stats, seconds, o.minSeconds, o.thresholds), clickedAt: s.clickedAt, stoppedAt };
  }, [teardown]);

  const cancel = useCallback(() => {
    const s = session.current;
    if (!s) return;
    s.cancelled = true;
    s.recorder.onstop = null;
    if (s.recorder.state !== "inactive") s.recorder.stop();
    teardown();
    setElapsed(0);
    setStatus("idle");
  }, [teardown]);

  return { status, elapsed, error, start, stop, cancel };
}
