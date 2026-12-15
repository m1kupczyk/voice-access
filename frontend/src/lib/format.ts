// Polish formatting: decimal comma, local time.

const dateTime = new Intl.DateTimeFormat("pl-PL", { dateStyle: "short", timeStyle: "medium" });
const dateOnly = new Intl.DateTimeFormat("pl-PL", { day: "2-digit", month: "2-digit" });

export function fmtNumber(x: number | null | undefined, digits = 3): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return x.toLocaleString("pl-PL", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function fmtPercent(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined) return "–";
  return `${fmtNumber(100 * x, digits)} %`;
}

/** Unix seconds -> local date and time. */
export function fmtTime(ts: number | null | undefined): string {
  if (ts === null || ts === undefined) return "–";
  return dateTime.format(new Date(ts * 1000));
}

export function fmtDay(iso: string): string {
  const [y, m, d] = iso.split("-").map(Number);
  return dateOnly.format(new Date(y ?? 1970, (m ?? 1) - 1, d ?? 1));
}

const BYTE_UNITS = ["B", "KB", "MB", "GB"] as const;
const BYTE_STEP = 1024;

/** Bytes -> "512 B", "1,5 KB", "2,0 MB" (binary steps). */
export function fmtBytes(n: number): string {
  let v = n;
  let i = 0;
  while (v >= BYTE_STEP && i < BYTE_UNITS.length - 1) {
    v /= BYTE_STEP;
    i += 1;
  }
  return `${i === 0 ? String(v) : fmtNumber(v, 1)} ${BYTE_UNITS[i]}`;
}

/** Seconds -> "m:ss", or "h:mm:ss" from one hour. */
export function fmtClock(seconds: number): string {
  const s = Math.max(0, Math.ceil(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export const SCENARIO_PL: Record<string, string> = {
  genuine: "Prawowity użytkownik",
  wrong_digits: "Błędne cyfry",
  impostor: "Podszywanie się",
  replay: "Odtworzenie nagrania",
  unlabeled: "Bez etykiety",
};

export const STATE_PL: Record<string, string> = {
  active: "Aktywne",
  pin_required: "Wymagany PIN",
  locked: "Zablokowane",
};

export const METHOD_PL: Record<string, string> = { voice: "Głos", pin: "PIN", password: "Hasło" };

/** attempts.source; pre_migration = voice attempts logged before the column existed (NULL, not backfilled). */
export const PRE_MIGRATION = "pre_migration";
export const SOURCE_PL: Record<string, string> = { login: "Logowanie", operator: "Tryb testowy", pin_change: "Zmiana PIN-u", [PRE_MIGRATION]: "Sprzed migracji" };

/** Source label of an attempt row: a voice row without a source predates the migration. */
export function sourceLabel(kind: "voice" | "pin", source: string | null): string {
  if (source === null) return kind === "voice" ? SOURCE_PL[PRE_MIGRATION] ?? "–" : "–";
  return SOURCE_PL[source] ?? source;
}

/** Login method as a phrase: "Zalogowano głosem" / "Zalogowano PIN-em". */
export const LOGGED_IN_PL: Record<string, string> = { voice: "Zalogowano głosem", pin: "Zalogowano PIN-em" };
