import { useEffect, useRef, useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, KeyRound, Loader2, Lock, Mic, RefreshCw, ShieldCheck, ShieldX } from "lucide-react";
import { toast } from "sonner";
import { AudioRecorder } from "@/components/AudioRecorder";
import { ChallengeDigits } from "@/components/ChallengeDigits";
import { MicCheck } from "@/components/MicCheck";
import { PinPad } from "@/components/PinPad";
import { UserLayout } from "@/components/UserLayout";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useCountdown } from "@/hooks/useCountdown";
import type { Recording } from "@/hooks/useRecorder";
import { api, ApiError } from "@/lib/api";
import { GRANTED_REDIRECT_MS, LOGIN_PIN_MAX, LOGIN_PIN_MIN } from "@/lib/constants";
import { errorMessage, loginFailure } from "@/lib/errors";
import { fmtClock, fmtTime } from "@/lib/format";
import { attemptsLeft, GLOSOWA, PIN_ATTEMPT } from "@/lib/plural";
import { reportTiming } from "@/lib/timing";

type Step =
  | { kind: "login"; notice?: string }
  | { kind: "challenge"; nonce: string; digits: string; deadline: number; ttl: number }
  | { kind: "verifying" }
  | { kind: "denied"; attemptsLeft?: number; message: string }
  | { kind: "granted"; method: "voice" | "pin" }
  | { kind: "pin"; attemptsLeft?: number; notice?: string; error?: string }
  | { kind: "locked"; until: number | null };

export function LoginPage() {
  const [login, setLogin] = useState("");
  const [step, setStep] = useState<Step>({ kind: "login" });
  const [busy, setBusy] = useState(false);
  const [pinResetKey, setPinResetKey] = useState(0);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const loginRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (step.kind !== "granted") return;
    const id = window.setTimeout(() => navigate("/konto"), GRANTED_REDIRECT_MS);
    return () => window.clearTimeout(id);
  }, [step, navigate]);

  const startVoice = async () => {
    const name = login.trim();
    if (!name) {
      loginRef.current?.focus();
      return;
    }
    setBusy(true);
    try {
      const ch = await api.voiceStart(name);
      setStep({ kind: "challenge", nonce: ch.nonce, digits: ch.digits, deadline: Date.now() / 1000 + ch.ttl_seconds, ttl: ch.ttl_seconds });
    } catch (e) {
      if (e instanceof ApiError && e.status === 403) {
        setStep({ kind: "login", notice: "Logowanie głosem jest teraz niedostępne dla tego konta. Jeśli system wymagał PIN-u, zaloguj się PIN-em. W innym przypadku skontaktuj się z administratorem." });
      } else {
        toast.error(errorMessage(e));
      }
    } finally {
      setBusy(false);
    }
  };

  const onSubmitLogin = (e: FormEvent) => {
    e.preventDefault();
    void startVoice();
  };

  const granted = async (method: "voice" | "pin") => {
    await qc.invalidateQueries({ queryKey: ["me"] });
    setStep({ kind: "granted", method });
  };

  const onRecording = async (rec: Recording) => {
    if (step.kind !== "challenge") return;
    const { nonce } = step;
    setStep({ kind: "verifying" });
    const sentAt = performance.now();
    let answeredAt = sentAt;
    try {
      await api.voiceVerify(nonce, rec.blob);
      answeredAt = performance.now();
      await granted("voice");
    } catch (e) {
      if (answeredAt === sentAt) answeredAt = performance.now();
      const f = loginFailure(e);
      if (e instanceof ApiError && e.status === 410) {
        setStep({ kind: "denied", message: "Wyzwanie wygasło przed wysłaniem nagrania. Ta próba nie została policzona.", attemptsLeft: f?.attempts_remaining });
      } else if (f?.next_step === "pin_required") {
        setPinResetKey((k) => k + 1);
        setStep({ kind: "pin", attemptsLeft: f.attempts_remaining, notice: "Wykorzystano limit prób głosowych. Zaloguj się PIN-em." });
      } else if (f?.next_step === "locked") {
        setStep({ kind: "locked", until: f.locked_until ?? null });
      } else if (f?.next_step === "voice") {
        setStep({ kind: "denied", message: "Nie udało się potwierdzić tożsamości głosem.", attemptsLeft: f.attempts_remaining });
      } else if (e instanceof ApiError && e.status === 400) {
        setStep({ kind: "denied", message: `${errorMessage(e)} Ta próba nie została policzona.` });
      } else {
        setStep({ kind: "denied", message: errorMessage(e) });
      }
    }
    void reportTiming(nonce, rec, sentAt, answeredAt);
  };

  const onPin = async (pin: string) => {
    setBusy(true);
    try {
      await api.pinLogin(login.trim(), pin);
      await granted("pin");
    } catch (e) {
      const f = loginFailure(e);
      setPinResetKey((k) => k + 1);
      if (f?.next_step === "locked") setStep({ kind: "locked", until: f.locked_until ?? null });
      else if (f?.next_step === "pin_required") setStep({ kind: "pin", attemptsLeft: f.attempts_remaining, error: "Nieprawidłowy PIN." });
      else setStep({ kind: "pin", error: errorMessage(e) });
    } finally {
      setBusy(false);
    }
  };

  const restart = () => setStep({ kind: "login" });

  return (
    <UserLayout>
      <div className="mx-auto flex w-full max-w-md flex-1 flex-col justify-center">
        <Card className="shadow-sm">
          {step.kind === "login" && (
            <>
              <CardHeader>
                <CardTitle className="text-xl">Zaloguj się głosem</CardTitle>
                <CardDescription>Podaj login. Wyświetlimy losowe cyfry do wypowiedzenia.</CardDescription>
              </CardHeader>
              <CardContent>
                <form onSubmit={onSubmitLogin} className="flex flex-col gap-4">
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="login">Login</Label>
                    <Input id="login" ref={loginRef} value={login} onChange={(e) => setLogin(e.target.value)} autoComplete="username" autoFocus required maxLength={64} />
                  </div>
                  {step.notice && (
                    <p className="rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">{step.notice}</p>
                  )}
                  <MicCheck />
                  <Button type="submit" size="lg" disabled={busy || !login.trim()}>
                    {busy ? <Loader2 className="animate-spin" /> : <Mic />} Dalej
                  </Button>
                  {step.notice && (
                    <Button type="button" variant="outline" onClick={() => setStep({ kind: "pin" })} disabled={!login.trim()}>
                      <KeyRound /> Zaloguj PIN-em
                    </Button>
                  )}
                </form>
              </CardContent>
            </>
          )}

          {step.kind === "challenge" && (
            <ChallengeStep step={step} login={login.trim()} onRecording={onRecording} onNew={startVoice} onBack={restart} busy={busy} />
          )}

          {step.kind === "verifying" && (
            <CardContent className="flex flex-col items-center gap-3 py-14" role="status" aria-live="polite">
              <Loader2 className="size-10 animate-spin text-primary" aria-hidden="true" />
              <p className="font-medium">Weryfikacja…</p>
              <p className="text-sm text-muted-foreground">Sprawdzamy cyfry, głos i nagranie.</p>
            </CardContent>
          )}

          {step.kind === "denied" && (
            <CardContent className="flex flex-col items-center gap-4 py-10 text-center" role="alert">
              <div className="flex size-16 items-center justify-center rounded-full bg-destructive/10 text-destructive">
                <ShieldX className="size-8" aria-hidden="true" />
              </div>
              <div>
                <h2 className="text-2xl font-semibold">Dostęp odmówiony</h2>
                <p className="mt-1 text-sm text-muted-foreground">{step.message}</p>
              </div>
              {step.attemptsLeft !== undefined && (
                <p className="rounded-full bg-muted px-3 py-1 text-sm font-medium">{attemptsLeft(step.attemptsLeft, GLOSOWA)}</p>
              )}
              <div className="flex flex-wrap justify-center gap-2">
                <Button onClick={startVoice} disabled={busy}>
                  <RefreshCw /> Spróbuj ponownie
                </Button>
                <Button variant="outline" onClick={restart}>
                  <ArrowLeft /> Zmień login
                </Button>
              </div>
            </CardContent>
          )}

          {step.kind === "granted" && (
            <CardContent className="flex flex-col items-center gap-4 py-10 text-center" role="status" aria-live="polite">
              <div className="flex size-16 items-center justify-center rounded-full bg-success/15 text-success">
                <ShieldCheck className="size-8" aria-hidden="true" />
              </div>
              <div>
                <h2 className="text-2xl font-semibold">Dostęp przyznany</h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  {step.method === "voice" ? "Zalogowano głosem." : "Zalogowano PIN-em."} Przekierowuję do konta…
                </p>
              </div>
              <Button onClick={() => navigate("/konto")}>Przejdź do konta</Button>
            </CardContent>
          )}

          {step.kind === "pin" && (
            <>
              <CardHeader>
                <CardTitle className="text-xl">Logowanie PIN-em</CardTitle>
                <CardDescription>Konto: <span className="font-medium text-foreground">{login.trim()}</span></CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4">
                {step.notice && <p className="rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">{step.notice}</p>}
                <p className="text-sm text-muted-foreground">Po PIN-ie sesja jest krótka, bez zmiany PIN-u i bez składania wniosków.</p>
                {step.error && <p className="text-center text-sm font-medium text-destructive" role="alert">{step.error}</p>}
                {step.attemptsLeft !== undefined && (
                  <p className="text-center text-sm font-medium text-muted-foreground">{attemptsLeft(step.attemptsLeft, PIN_ATTEMPT)}</p>
                )}
                <PinPad key={pinResetKey} onSubmit={onPin} minLength={LOGIN_PIN_MIN} maxLength={LOGIN_PIN_MAX} disabled={busy} />
                <Button variant="ghost" onClick={restart} className="self-center">
                  <ArrowLeft /> Wróć
                </Button>
              </CardContent>
            </>
          )}

          {step.kind === "locked" && <LockedStep until={step.until} onDone={restart} />}
        </Card>
      </div>
    </UserLayout>
  );
}

function ChallengeStep({ step, login, onRecording, onNew, onBack, busy }: {
  step: Extract<Step, { kind: "challenge" }>;
  login: string;
  onRecording: (r: Recording) => void;
  onNew: () => void;
  onBack: () => void;
  busy: boolean;
}) {
  const left = useCountdown(step.deadline) ?? 0;
  const expired = left <= 0;
  return (
    <>
      <CardHeader>
        <CardTitle className="text-xl">Wypowiedz cyfry</CardTitle>
        <CardDescription>Konto: <span className="font-medium text-foreground">{login}</span>. Naciśnij „Nagrywaj”, wypowiedz cyfry i zatrzymaj nagranie.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-6">
        <ChallengeDigits digits={step.digits} deadline={step.deadline} ttl={step.ttl} />
        {expired ? (
          <Button onClick={onNew} disabled={busy}>
            <RefreshCw /> Pobierz nowe cyfry
          </Button>
        ) : (
          <AudioRecorder kind="challenge" onComplete={onRecording} stopLabel="Zatrzymaj i wyślij" />
        )}
        <Button variant="ghost" onClick={onBack} className="self-start">
          <ArrowLeft /> Wróć
        </Button>
      </CardContent>
    </>
  );
}

function LockedStep({ until, onDone }: { until: number | null; onDone: () => void }) {
  const left = useCountdown(until);
  const over = left !== null && left <= 0;
  return (
    <CardContent className="flex flex-col items-center gap-4 py-10 text-center" role="alert">
      <div className="flex size-16 items-center justify-center rounded-full bg-destructive/10 text-destructive">
        <Lock className="size-8" aria-hidden="true" />
      </div>
      <div>
        <h2 className="text-2xl font-semibold">Konto zablokowane</h2>
        {until === null ? (
          <p className="mt-1 text-sm text-muted-foreground">Wykorzystano limit prób. Skontaktuj się z administratorem, aby odblokować konto.</p>
        ) : over ? (
          <p className="mt-1 text-sm text-muted-foreground">Blokada wygasła. Możesz zalogować się ponownie.</p>
        ) : (
          <p className="mt-1 text-sm text-muted-foreground">Wykorzystano limit prób. Blokada do {fmtTime(until)}.</p>
        )}
      </div>
      {until !== null && !over && (
        <p className="font-mono text-4xl font-semibold tabular-nums" role="timer" aria-label="Czas do końca blokady">{fmtClock(left ?? 0)}</p>
      )}
      {(until === null || over) && (
        <Button onClick={onDone} variant={over ? "default" : "outline"}>
          <ArrowLeft /> {over ? "Zaloguj ponownie" : "Wróć"}
        </Button>
      )}
    </CardContent>
  );
}
