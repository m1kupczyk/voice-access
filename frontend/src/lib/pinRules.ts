// Client-side preview of the server PIN rules (auth.pin, src/api/security.py). Advice only:
// the server re-checks every PIN, including its list of rejected common PINs.

export interface PinCheck {
  id: "digits" | "length" | "repeated" | "sequential";
  label: string;
  ok: boolean;
}

export function isSequential(pin: string): boolean {
  if (pin.length < 2) return false;
  const steps = new Set<number>();
  for (let i = 1; i < pin.length; i++) steps.add(Number(pin[i]) - Number(pin[i - 1]));
  return steps.size === 1 && (steps.has(1) || steps.has(-1));
}

export function pinChecks(pin: string, minLen: number, maxLen: number): PinCheck[] {
  const digits = /^[0-9]+$/.test(pin);
  return [
    { id: "digits", label: "tylko cyfry", ok: digits },
    { id: "length", label: `od ${minLen} do ${maxLen} cyfr`, ok: pin.length >= minLen && pin.length <= maxLen },
    { id: "repeated", label: "nie jedna powtórzona cyfra (np. 1111)", ok: pin.length > 0 && new Set(pin).size > 1 },
    { id: "sequential", label: "nie ciąg rosnący ani malejący (np. 1234, 9876)", ok: pin.length > 0 && !isSequential(pin) },
  ];
}
