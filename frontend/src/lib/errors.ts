import { ApiError } from "@/lib/api";
import type { LoginFailure, NextStep } from "@/lib/types";

/** Exact server details (src/api) mapped to Polish UI messages. */
const DETAIL_PL: Record<string, string> = {
  "authentication failed": "Uwierzytelnienie nie powiodło się.",
  "not authenticated": "Nie jesteś zalogowany lub sesja wygasła.",
  "voice login not available": "Logowanie głosem jest niedostępne dla tego konta.",
  "admin session required": "Wymagana sesja administratora.",
  "missing CSRF header": "Żądanie odrzucone przez zabezpieczenie CSRF.",
  "challenge expired": "Wyzwanie wygasło. Pobierz nowe cyfry.",
  "challenge already used": "To wyzwanie zostało już użyte. Pobierz nowe cyfry.",
  "challenge issued for another user": "Wyzwanie wydano dla innego użytkownika.",
  "unknown challenge nonce": "Nieznane wyzwanie. Pobierz nowe cyfry.",
  "user already exists": "Użytkownik o tej nazwie już istnieje.",
  "empty audio upload": "Nagranie jest puste.",
  "audio decoding timed out": "Nie udało się odczytać nagrania (przekroczony czas).",
  "no speech in the recording": "W nagraniu nie słychać głosu. Sprawdź, czy mikrofon nie jest wyciszony i czy wybrano właściwy, a potem nagraj ponownie.",
  "PIN must not be one repeated digit": "PIN nie może być jedną powtórzoną cyfrą (np. 111111). Wybierz inny.",
  "PIN must not be a run of digits": "PIN nie może być ciągiem kolejnych cyfr (np. 123456 lub 654321). Wybierz inny.",
  "PIN is too common": "Ten PIN jest zbyt popularny i łatwy do odgadnięcia. Wybierz inny, np. losowe cyfry.",
  "no PIN set; ask the administrator": "Konto nie ma ustawionego PIN-u. Skontaktuj się z administratorem.",
  "audio_base64 is not valid base64": "Nieprawidłowe dane nagrania.",
  "network error": "Brak połączenia z serwerem.",
  "voice session required": "Ta czynność wymaga zalogowania głosem. Sesja otwarta PIN-em ma ograniczone uprawnienia.",
  "too many requests today": "Wykorzystano dzienny limit wniosków. Spróbuj jutro.",
  "a request is already pending": "Masz już oczekujący wniosek. Poczekaj na decyzję administratora.",
  "request is not pending": "Wniosek nie oczekuje już na decyzję (rozpatrzony lub wygasły).",
  "re-enrollment requests are approved by re-enrolling the user at the station": "Wniosek o ponowną rejestrację zatwierdza akcja „Zarejestruj od nowa” przy stanowisku.",
};

const PATTERNS: [RegExp, (m: RegExpMatchArray) => string][] = [
  [/^PIN must be (\d+)-(\d+) digits$/, (m) => `PIN musi mieć od ${m[1]} do ${m[2]} cyfr.`],
  [/^audio too short: ([\d.]+) s < ([\d.]+) s$/, (m) => `Nagranie jest za krótkie (${m[1]?.replace(".", ",")} s, minimum ${m[2]?.replace(".", ",")} s).`],
  [/^enrollment speech too short: ([\d.]+) s < ([\d.]+) s$/, (m) => `Za mało mowy w nagraniu (${m[1]?.replace(".", ",")} s, wymagane co najmniej ${m[2]?.replace(".", ",")} s, liczone bez ciszy i pauz). Nagraj dłuższą swobodną wypowiedź.`],
  [/^cannot decode audio/, () => "Nie udało się odczytać nagrania. Spróbuj ponownie."],
  [/^upload larger than/, () => "Nagranie jest za duże."],
  [/^unknown user/, () => "Nie znaleziono użytkownika."],
  [/^unknown request/, () => "Nie znaleziono wniosku."],
  [/^note longer than (\d+)/, (m) => `Notatka może mieć najwyżej ${m[1]} znaków.`],
  [/^request embedding is for/, () => "Próbka we wniosku pochodzi z innego modelu niż obecnie używany."],
  [/^user has no enrollment/, () => "Użytkownik nie ma nagrania wzorcowego."],
  [/^name must be/, () => "Nazwa ma nieprawidłową długość."],
  [/^scenario must be one of/, () => "Nieprawidłowy scenariusz."],
  [/must be in \[/, () => "Wartość spoza dozwolonego zakresu."],
  [/^pin_length_min must not exceed/, () => "Minimalna długość PIN-u nie może przekraczać maksymalnej."],
  [/^ffmpeg not found/, () => "Serwer nie może dekodować nagrań (brak ffmpeg)."],
];

const STATUS_PL: Record<number, string> = {
  0: "Brak połączenia z serwerem.",
  401: "Nie jesteś zalogowany lub sesja wygasła.",
  403: "Brak uprawnień.",
  404: "Nie znaleziono.",
  409: "Konflikt danych.",
  410: "Zasób wygasł.",
  413: "Nagranie jest za duże.",
  429: "Za dużo wniosków. Spróbuj później.",
  422: "Nieprawidłowe dane.",
};

/** What to improve, for every reason of src/verification/enroll_quality.py. */
const ENROLL_REASON_PL: Record<string, string> = {
  speech_too_short: "Za mało mowy: mów dłużej, bez długich przerw.",
  too_quiet: "Za cicho: podejdź bliżej do mikrofonu lub mów głośniej.",
  clipping: "Dźwięk jest przesterowany: odsuń się od mikrofonu, mów ciszej lub zmniejsz poziom wejścia.",
  noisy: "Za duży szum w tle: zamknij okna, wyłącz głośne urządzenia lub zmień pomieszczenie.",
  mixed_voices: "Głos zmienia się w trakcie nagrania: mówić może tylko jedna osoba, cały czas do mikrofonu.",
};

/** Polish hints for enrollment quality codes; unknown codes are skipped. */
export function enrollHints(codes: unknown): string[] {
  if (!Array.isArray(codes)) return [];
  return codes.map((c) => ENROLL_REASON_PL[String(c)]).filter((t): t is string => t !== undefined);
}

/** Polish message for any error thrown by the API client (or anything else). */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.detail === "enrollment recording rejected") {
      return ["Nagranie odrzucone.", ...enrollHints(err.body.reasons), "Nagraj ponownie."].join(" ");
    }
    const exact = DETAIL_PL[err.detail];
    if (exact) return exact;
    for (const [re, fmt] of PATTERNS) {
      const m = err.detail.match(re);
      if (m) return fmt(m);
    }
    if (err.status >= 500) return "Błąd serwera. Spróbuj ponownie później.";
    return STATUS_PL[err.status] ?? "Wystąpił nieoczekiwany błąd.";
  }
  return "Wystąpił nieoczekiwany błąd.";
}

const STEPS: readonly NextStep[] = ["voice", "pin_required", "locked"];

/** Login refusal details (next step, attempts left, lock end) or null if the body has none. */
export function loginFailure(err: unknown): Required<Pick<LoginFailure, "next_step">> & LoginFailure | null {
  if (!(err instanceof ApiError)) return null;
  const step = err.body.next_step;
  if (typeof step !== "string" || !STEPS.includes(step as NextStep)) return null;
  const left = err.body.attempts_remaining;
  const until = err.body.locked_until;
  return {
    detail: err.detail,
    next_step: step as NextStep,
    attempts_remaining: typeof left === "number" ? left : undefined,
    locked_until: typeof until === "number" ? until : null,
  };
}

export function isUnauthorized(err: unknown): boolean {
  return err instanceof ApiError && err.status === 401;
}
