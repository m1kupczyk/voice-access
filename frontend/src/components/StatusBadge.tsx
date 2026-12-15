import { CircleCheck, KeyRound, Lock } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { STATE_PL } from "@/lib/format";
import type { AuthState } from "@/lib/types";

/** Account state with icon + label (never colour alone). */
export function StatusBadge({ state }: { state: AuthState }) {
  if (state === "locked") return <Badge variant="destructive"><Lock aria-hidden="true" /> {STATE_PL.locked}</Badge>;
  if (state === "pin_required") return <Badge variant="warning"><KeyRound aria-hidden="true" /> {STATE_PL.pin_required}</Badge>;
  return <Badge variant="success"><CircleCheck aria-hidden="true" /> {STATE_PL.active}</Badge>;
}
