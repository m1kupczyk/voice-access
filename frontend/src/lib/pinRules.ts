// Client-side preview of the server PIN rules (auth.pin, src/api/security.py). Advice only:
// the server re-checks every PIN. Only the rules the server reports as active in /health
// (pin_policy) are shown and checked; the list of rejected common PINs is never sent.
import type { PinPolicy } from "@/lib/types";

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

export function pinChecks(pin: string, policy: PinPolicy): PinCheck[] {
  const { min_length: minLen, max_length: maxLen } = policy;
  const checks: PinCheck[] = [
    { id: "digits", label: "tylko cyfry", ok: /^[0-9]+$/.test(pin) },
    { id: "length", label: `od ${minLen} do ${maxLen} cyfr`, ok: pin.length >= minLen && pin.length <= maxLen },
  ];
  if (policy.reject_repeated) {
    checks.push({ id: "repeated", label: "nie jedna powtórzona cyfra (np. 111111)", ok: pin.length > 0 && new Set(pin).size > 1 });
  }
  if (policy.reject_sequential) {
    checks.push({ id: "sequential", label: "nie ciąg rosnący ani malejący (np. 123456, 654321)", ok: pin.length > 0 && !isSequential(pin) });
  }
  return checks;
}

/** "Unikaj ..." hint listing the active rules, or null when the server enforces none of them. */
export function pinHint(policy: PinPolicy): string | null {
  const parts = [
    policy.reject_repeated && "powtórzeń (111111)",
    policy.reject_sequential && "sekwencji (123456)",
    policy.reject_common && "popularnych PIN-ów",
  ].filter((p): p is string => Boolean(p));
  if (parts.length === 0) return null;
  const list = parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(", ")} i ${parts[parts.length - 1]}`;
  return `Unikaj ${list}.`;
}
