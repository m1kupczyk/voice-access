import type { Health, QualityHintThresholds } from "@/lib/types";

/** Running signal statistics of a recording (client side only). */
export interface LevelStats {
  sumSquares: number;
  samples: number;
  clipped: number;
  peak: number;
}

export function emptyStats(): LevelStats {
  return { sumSquares: 0, samples: 0, clipped: 0, peak: 0 };
}

/** Adds one block of float samples in [-1, 1] to the running stats (mutates and returns it). */
export function accumulate(stats: LevelStats, block: Float32Array, clipLevel: number): LevelStats {
  for (let i = 0; i < block.length; i++) {
    const v = block[i] ?? 0;
    const a = Math.abs(v);
    stats.sumSquares += v * v;
    if (a >= clipLevel) stats.clipped += 1;
    if (a > stats.peak) stats.peak = a;
  }
  stats.samples += block.length;
  return stats;
}

export function rmsDbfs(stats: LevelStats): number {
  if (stats.samples === 0 || stats.sumSquares === 0) return -Infinity;
  return 10 * Math.log10(stats.sumSquares / stats.samples);
}

export type QualityHint = "too_quiet" | "clipping" | "too_short";

export const HINT_PL: Record<QualityHint, string> = {
  too_quiet: "Nagranie jest bardzo ciche. Mów głośniej lub bliżej mikrofonu.",
  clipping: "Sygnał jest przesterowany. Odsuń się od mikrofonu lub mów ciszej.",
  too_short: "Nagranie jest za krótkie.",
};

/**
 * Hints for the user, from thresholds served by /health (api.quality_hints).
 * They are advice only and never block or change any server decision.
 */
export function qualityHints(stats: LevelStats, seconds: number, minSeconds: number, t: QualityHintThresholds): QualityHint[] {
  const out: QualityHint[] = [];
  if (seconds < minSeconds) out.push("too_short");
  if (stats.samples > 0) {
    if (rmsDbfs(stats) < t.min_rms_dbfs) out.push("too_quiet");
    if (stats.clipped / stats.samples > t.max_clip_fraction) out.push("clipping");
  }
  return out;
}

/**
 * Duration below which the recorder shows "too short".
 * Enrollment: the server minimum api.min_enroll_speech_seconds (VAD speech). Speech never exceeds
 * the duration, so a shorter recording is always rejected and one the server accepts is never
 * flagged; quality_hints.min_seconds_enroll is only the recommendation in the wizard text.
 */
export function minRecordingSeconds(kind: "challenge" | "enroll", health: Pick<Health, "quality_hints" | "min_enroll_speech_seconds">): number {
  return kind === "enroll" ? health.min_enroll_speech_seconds : health.quality_hints.min_seconds_challenge;
}

/** Instant level of a block for the meter, 0..1 (RMS mapped from -60..0 dBFS). */
export function meterLevel(block: Float32Array): number {
  let s = 0;
  for (let i = 0; i < block.length; i++) s += (block[i] ?? 0) ** 2;
  if (!block.length || s === 0) return 0;
  const db = 10 * Math.log10(s / block.length);
  return Math.min(1, Math.max(0, (db + 60) / 60));
}
