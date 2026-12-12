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

export const REASON_PL: Record<string, string> = {
  speaker: "Głos",
  digits: "Cyfry",
  both: "Głos i cyfry",
  expired: "Wygasło",
  replay_cm: "Detekcja odtworzenia",
  other: "Inne",
};

export const STATE_PL: Record<string, string> = {
  active: "Aktywne",
  pin_required: "Wymagany PIN",
  locked: "Zablokowane",
};

export const METHOD_PL: Record<string, string> = { voice: "Głos", pin: "PIN", password: "Hasło" };

export const SOURCE_PL: Record<string, string> = { login: "Logowanie", operator: "Tryb testowy", pin_change: "Zmiana PIN-u" };
