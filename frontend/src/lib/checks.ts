/** One check result: true = passed, false = failed, null = not evaluated (or CM disabled). */
export type CheckValue = boolean | null;

export interface Checks {
  speaker: CheckValue;
  digits: CheckValue;
  cm: CheckValue;
  expired?: boolean;
}

/** Stored attempt columns (0/1/null) -> checks; CM without a score was disabled (cm_ok stored as 1). */
export function checksOfRow(r: { digits_ok: number | null; score_ok: number | null; cm_ok: number | null; cm_score: number | null; reject_reason: string | null }): Checks {
  const b = (v: number | null): CheckValue => (v === null ? null : v === 1);
  return {
    speaker: b(r.score_ok),
    digits: b(r.digits_ok),
    cm: r.cm_score === null ? null : b(r.cm_ok),
    expired: r.reject_reason === "expired",
  };
}
