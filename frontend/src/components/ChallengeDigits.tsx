import { Timer } from "lucide-react";
import { useCountdown } from "@/hooks/useCountdown";
import { fmtClock } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Large digit string with the challenge TTL countdown (deadline in client seconds). */
export function ChallengeDigits({ digits, deadline, ttl }: { digits: string; deadline: number; ttl: number }) {
  const left = useCountdown(deadline) ?? 0;
  const expired = left <= 0;
  const frac = ttl > 0 ? left / ttl : 0;
  return (
    <div className="flex flex-col items-center gap-3">
      <p className="text-sm text-muted-foreground">Wypowiedz po polsku cyfry:</p>
      <div className={cn("font-mono text-5xl font-semibold tracking-[0.35em] tabular-nums sm:text-6xl", expired && "text-muted-foreground line-through")} aria-label={`Cyfry: ${digits.split("").join(" ")}`}>
        {digits}
      </div>
      <div className="flex w-full max-w-xs flex-col gap-1.5">
        <div className="h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
          <div className={cn("h-full rounded-full transition-[width] duration-200", frac > 0.25 ? "bg-primary" : "bg-destructive")} style={{ width: `${Math.max(0, Math.min(1, frac)) * 100}%` }} />
        </div>
        <p className={cn("flex items-center justify-center gap-1.5 text-sm tabular-nums", expired ? "text-destructive" : "text-muted-foreground")} role="timer" aria-live={expired ? "assertive" : "off"}>
          <Timer className="size-4" aria-hidden="true" />
          {expired ? "Wyzwanie wygasło" : `Ważne jeszcze ${fmtClock(left)}`}
        </p>
      </div>
    </div>
  );
}
