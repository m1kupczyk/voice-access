// Polish number agreement via Intl.PluralRules("pl"): 1 próba, 2 próby, 5 prób, 22 próby, 0 prób.

const rules = new Intl.PluralRules("pl-PL");

/** Phrase for the plural category of n; "other" (fractions) takes the "few" form. */
export function pl(n: number, one: string, few: string, many: string): string {
  const c = rules.select(n);
  if (c === "one") return one;
  if (c === "many") return many;
  return few;
}

/** "n noun" with the noun in the right form, e.g. count(5, PROBA) -> "5 prób". */
export function count(n: number, forms: readonly [string, string, string]): string {
  return `${n.toLocaleString("pl-PL")} ${pl(n, ...forms)}`;
}

export const PROBA = ["próba", "próby", "prób"] as const;
export const WPIS = ["wpis", "wpisy", "wpisów"] as const;
export const CYFRA = ["cyfra", "cyfry", "cyfr"] as const;
export const REKORD = ["rekord", "rekordy", "rekordów"] as const;
export const DZIEN = ["dzień", "dni", "dni"] as const;
export const ZMIANA = ["zmiana", "zmiany", "zmian"] as const;
export const KONTO_ZABLOKOWANE = ["konto zablokowane", "konta zablokowane", "kont zablokowanych"] as const;
export const NAGRANIE_WZORCOWE = ["nagranie wzorcowe", "nagrania wzorcowe", "nagrań wzorcowych"] as const;
export const PROBKA = ["próbka", "próbki", "próbek"] as const;
export const WNIOSEK = ["wniosek", "wnioski", "wniosków"] as const;
export const WSKAZOWKA = ["wskazówka", "wskazówki", "wskazówek"] as const;

export const NONE = ["", "", ""] as const;
export const GLOSOWA = ["głosowa", "głosowe", "głosowych"] as const;
export const PIN_ATTEMPT = ["PIN", "PIN", "PIN"] as const;

/** "Pozostała 1 próba głosowa" / "Pozostały 2 próby głosowe" / "Pozostało 5 prób głosowych". */
export function attemptsLeft(n: number, adjective: readonly [string, string, string] = NONE): string {
  return pl(n, `Pozostała ${n} próba ${adjective[0]}`, `Pozostały ${n} próby ${adjective[1]}`, `Pozostało ${n} prób ${adjective[2]}`).trimEnd();
}

/** "była 1 nieudana próba" / "były 2 nieudane próby" / "było 5 nieudanych prób". */
export function failedAttempts(n: number): string {
  return pl(n, `była ${n} nieudana próba`, `były ${n} nieudane próby`, `było ${n} nieudanych prób`);
}
