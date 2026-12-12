import { useEffect, useState } from "react";

const TICK_MS = 250;

/** Seconds left until `deadline` (Unix seconds, client clock); null deadline -> null. */
export function secondsLeft(deadline: number, nowMs: number): number {
  return Math.max(0, deadline - nowMs / 1000);
}

export function useCountdown(deadline: number | null): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (deadline === null) return;
    const id = window.setInterval(() => {
      const t = Date.now();
      setNow(t);
      if (secondsLeft(deadline, t) <= 0) window.clearInterval(id);
    }, TICK_MS);
    return () => window.clearInterval(id);
  }, [deadline]);
  return deadline === null ? null : secondsLeft(deadline, now);
}
