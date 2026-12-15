// One fixed meaning -> colour map for the whole admin panel (badges, charts, check marks).
// Meaning never by colour alone: every badge also has an icon or a label.

/** Outcome / check tone -> Badge variant (components/ui/badge.tsx). */
export const TONE_BADGE = { ok: "success", fail: "destructive", warn: "warning", none: "outline" } as const;
export type Tone = keyof typeof TONE_BADGE;

/** Outcome / check tone -> CSS colour (charts, icons). */
export const TONE_COLOR: Record<Tone, string> = {
  ok: "var(--success)",
  fail: "var(--destructive)",
  warn: "var(--warning)",
  none: "var(--muted-foreground)",
};

/** Daily attempts: granted = success, denied = destructive; PIN is the lighter tint of the same meaning. */
export const DAILY_COLOR = {
  voice_accepted: TONE_COLOR.ok,
  pin_accepted: "color-mix(in oklch, var(--success) 45%, var(--card))",
  voice_rejected: TONE_COLOR.fail,
  pin_rejected: "color-mix(in oklch, var(--destructive) 45%, var(--card))",
} as const;

/** Scenario label -> categorical slot, fixed by name (never by rank in the data). */
const SCENARIO_COLOR: Record<string, string> = {
  genuine: "var(--series-1)",
  impostor: "var(--series-2)",
  wrong_digits: "var(--series-4)",
  replay: "var(--series-5)",
  unlabeled: "var(--muted-foreground)",
};

export function scenarioColor(s: string): string {
  return SCENARIO_COLOR[s] ?? "var(--series-3)";
}
