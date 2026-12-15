// Enrollment requests (/konto and the admin "Wnioski" page): labels and server notes in Polish.
import type { Tone } from "@/lib/colors";
import type { EnrollRequestKind, EnrollRequestStatus } from "@/lib/types";

export const REQUEST_KIND_PL: Record<EnrollRequestKind, string> = {
  add_sample: "Dogranie próbki",
  reenroll: "Ponowna rejestracja",
};

export const REQUEST_STATUS_PL: Record<EnrollRequestStatus, string> = {
  pending: "Oczekuje",
  approved: "Zatwierdzony",
  rejected: "Odrzucony",
  expired: "Wygasł",
};

export const REQUEST_STATUS_TONE: Record<EnrollRequestStatus, Tone> = {
  pending: "warn",
  approved: "ok",
  rejected: "fail",
  expired: "none",
};

/** Notes written by the server (src/api/enroll_requests.py); admin notes are shown as typed. */
const SERVER_NOTES: Record<string, string> = {
  "automatic: sample not accepted": "Próbka nie została przyjęta.",
  "automatic: superseded by re-enrollment": "Odrzucony automatycznie: głos zarejestrowano ponownie.",
};

/** Failed check of an automatically rejected sample (admin view only; users never see it). */
export const SAMPLE_REJECT_PL: Record<string, string> = {
  speaker: "Mówca poniżej progu",
  replay_cm: "CM: podejrzenie odtworzenia",
};

export function requestNote(note: string | null): string | null {
  if (!note) return null;
  return SERVER_NOTES[note] ?? note;
}
