import type { AdminSettings, SettingKey } from "@/lib/types";

export const SETTING_FIELDS: { key: SettingKey; label: string; help: string; unit?: string }[] = [
  { key: "voice_max_attempts", label: "Limit prób głosowych", help: "Odrzucone próby głosowe, po których wymagany jest PIN." },
  { key: "pin_max_attempts", label: "Limit prób PIN", help: "Błędne PIN-y, po których konto jest blokowane." },
  { key: "lock_minutes", label: "Czas blokady", help: "0 = do odblokowania przez administratora.", unit: "min" },
  { key: "session_ttl_minutes", label: "Czas sesji", help: "Bezwzględny czas ważności sesji. Sesja po PIN-ie jest krótsza (auth.session.pin_ttl_minutes w config.yaml).", unit: "min" },
  { key: "pin_length_min", label: "Minimalna długość PIN-u", help: "Dotyczy nowych PIN-ów; istniejące pozostają ważne.", unit: "cyfr" },
  { key: "pin_length_max", label: "Maksymalna długość PIN-u", help: "Dotyczy nowych PIN-ów.", unit: "cyfr" },
];

export type Draft = Record<SettingKey, string>;

export function toDraft(v: AdminSettings["values"]): Draft {
  return Object.fromEntries(SETTING_FIELDS.map((f) => [f.key, String(v[f.key])])) as Draft;
}

/** Field errors with the server ranges (the server validates again). */
export function validateSettings(d: Draft, s: AdminSettings): Partial<Record<SettingKey, string>> {
  const errs: Partial<Record<SettingKey, string>> = {};
  for (const { key } of SETTING_FIELDS) {
    const r = s.ranges[key];
    const n = Number(d[key]);
    if (d[key].trim() === "" || !Number.isInteger(n)) errs[key] = "Podaj liczbę całkowitą.";
    else if (n < r.min || n > r.max) errs[key] = `Dozwolony zakres: ${r.min}–${r.max}.`;
  }
  if (!errs.pin_length_min && !errs.pin_length_max && Number(d.pin_length_min) > Number(d.pin_length_max)) {
    errs.pin_length_max = "Nie może być mniejsza niż długość minimalna.";
  }
  return errs;
}
