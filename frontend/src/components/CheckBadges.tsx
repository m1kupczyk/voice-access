import { CircleCheck, CircleX, Clock, Minus } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { Checks, CheckValue } from "@/lib/checks";
import { TONE_BADGE, type Tone } from "@/lib/colors";


const CHECKS: { key: keyof Omit<Checks, "expired">; label: string; title: string }[] = [
  { key: "speaker", label: "Mówca", title: "Weryfikacja mówcy" },
  { key: "digits", label: "Cyfry", title: "Cyfry (ASR)" },
  { key: "cm", label: "CM", title: "Detekcja odtworzenia (CM)" },
];

function tone(v: CheckValue): Tone {
  return v === null ? "none" : v ? "ok" : "fail";
}

const STATE_PL: Record<Tone, string> = { ok: "zaliczona", fail: "niezaliczona", warn: "", none: "nie oceniono" };

/** Admin view only: the three checks of a voice attempt as separate badges (icon + label). */
export function CheckBadges({ checks }: { checks: Checks }) {
  if (checks.expired) {
    return <Badge variant={TONE_BADGE.none} title="Wyzwanie wygasło przed weryfikacją"><Clock aria-hidden="true" /> Wygasło</Badge>;
  }
  return (
    <span className="inline-flex gap-1">
      {CHECKS.map((c) => {
        const t = tone(checks[c.key]);
        const Icon = t === "ok" ? CircleCheck : t === "fail" ? CircleX : Minus;
        return (
          <Badge key={c.key} variant={TONE_BADGE[t]} title={`${c.title}: ${STATE_PL[t]}`}>
            <Icon aria-hidden="true" /> {c.label}
            <span className="sr-only">: {STATE_PL[t]}</span>
          </Badge>
        );
      })}
    </span>
  );
}
