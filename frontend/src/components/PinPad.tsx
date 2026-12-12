import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Delete, LogIn } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface Props {
  onSubmit: (pin: string) => void;
  minLength: number;
  maxLength: number;
  disabled?: boolean;
  submitLabel?: string;
}

const KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];

/**
 * Numeric keypad with masked entry; physical keys 0-9, Backspace, Escape and Enter work too.
 * Give it a new `key` to clear the entry (e.g. after a rejected attempt).
 */
export function PinPad({ onSubmit, minLength, maxLength, disabled, submitLabel = "Zaloguj" }: Props) {
  const [pin, setPin] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    rootRef.current?.focus();
  }, []);

  const press = useCallback((d: string) => setPin((p) => (p.length < maxLength ? p + d : p)), [maxLength]);
  const back = useCallback(() => setPin((p) => p.slice(0, -1)), []);
  const canSubmit = !disabled && pin.length >= minLength;
  const submit = () => {
    if (canSubmit) onSubmit(pin);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (/^[0-9]$/.test(e.key)) {
      e.preventDefault();
      press(e.key);
    } else if (e.key === "Backspace") {
      e.preventDefault();
      back();
    } else if (e.key === "Escape") {
      setPin("");
    } else if (e.key === "Enter" && e.target === e.currentTarget) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div
      ref={rootRef}
      tabIndex={0}
      onKeyDown={onKeyDown}
      className="mx-auto flex w-full max-w-xs flex-col gap-4 rounded-xl outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50"
      role="group"
      aria-label="Klawiatura PIN"
    >
      <div className="flex h-12 items-center justify-center gap-2" aria-live="polite" aria-label={`Wprowadzono cyfr: ${pin.length}`} data-testid="pin-display">
        {pin.length === 0 ? (
          <span className="text-sm text-muted-foreground">Wpisz PIN</span>
        ) : (
          Array.from({ length: pin.length }, (_, i) => <span key={i} className="size-3.5 rounded-full bg-foreground" aria-hidden="true" />)
        )}
      </div>
      <div className="grid grid-cols-3 gap-2">
        {KEYS.map((k) => (
          <PadKey key={k} label={k} onClick={() => press(k)} disabled={disabled} />
        ))}
        <Button type="button" variant="ghost" className="h-14" onClick={back} disabled={disabled || !pin} aria-label="Usuń ostatnią cyfrę">
          <Delete className="size-5" />
        </Button>
        <PadKey label="0" onClick={() => press("0")} disabled={disabled} />
        <Button type="button" variant="ghost" className="h-14 text-sm" onClick={() => setPin("")} disabled={disabled || !pin}>
          Wyczyść
        </Button>
      </div>
      <Button type="button" size="lg" onClick={submit} disabled={!canSubmit}>
        <LogIn /> {submitLabel}
      </Button>
    </div>
  );
}

function PadKey({ label, onClick, disabled }: { label: string; onClick: () => void; disabled?: boolean }) {
  return (
    <Button type="button" variant="outline" className={cn("h-14 text-xl font-semibold tabular-nums")} onClick={onClick} disabled={disabled} aria-label={`Cyfra ${label}`}>
      {label}
    </Button>
  );
}
