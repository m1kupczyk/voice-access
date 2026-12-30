import { useState } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, Check, CircleCheck, CircleX, FlaskConical, Loader2, RotateCcw, UserPlus } from "lucide-react";
import { AudioRecorder, QualityHints } from "@/components/AudioRecorder";
import { ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { useHealth } from "@/hooks/useHealth";
import type { Recording } from "@/hooks/useRecorder";
import { api } from "@/lib/api";
import { enrollHints, errorMessage } from "@/lib/errors";
import { fmtNumber } from "@/lib/format";
import { pinChecks } from "@/lib/pinRules";
import { count, CYFRA, WSKAZOWKA } from "@/lib/plural";
import type { CreateUserResult } from "@/lib/types";
import { cn } from "@/lib/utils";

const STEPS = ["Nazwa", "Nagranie", "PIN", "Potwierdzenie"] as const;
const NAME_MAX = 64; // api.max_name_length (the server re-checks)

export function NewUserPage() {
  const [step, setStep] = useState(0);
  const [name, setName] = useState("");
  const [rec, setRec] = useState<Recording | null>(null);
  const [pin, setPin] = useState("");
  const [repeat, setRepeat] = useState("");
  const [done, setDone] = useState<CreateUserResult | null>(null);
  const settings = useQuery({ queryKey: ["admin-settings"], queryFn: api.settings });
  const health = useHealth();
  const qc = useQueryClient();

  const create = useMutation({
    mutationFn: () => api.createUser(name.trim(), pin, rec!.blob),
    onSuccess: (r) => {
      setDone(r);
      setPin("");
      setRepeat("");
      void qc.invalidateQueries({ queryKey: ["admin-users"] });
    },
  });

  const reset = () => {
    setStep(0);
    setName("");
    setRec(null);
    setPin("");
    setRepeat("");
    setDone(null);
    create.reset();
  };

  if (settings.isError) return <ErrorState error={settings.error} onRetry={() => settings.refetch()} />;
  const minLen = settings.data?.values.pin_length_min ?? 0;
  const maxLen = settings.data?.values.pin_length_max ?? 0;
  const policy = health.data?.pin_policy;
  const checks = policy ? pinChecks(pin, { ...policy, min_length: minLen, max_length: maxLen }) : [];
  const pinOk = checks.length > 0 && checks.every((c) => c.ok) && pin === repeat;

  if (done) {
    return (
      <>
        <PageHeader title="Nowy użytkownik" />
        <Card className="mx-auto max-w-lg">
          <CardContent className="flex flex-col items-center gap-4 py-10 text-center" role="status">
            <div className="flex size-14 items-center justify-center rounded-full bg-success/15 text-success"><CircleCheck className="size-7" aria-hidden="true" /></div>
            <div>
              <h2 className="text-xl font-semibold">Zarejestrowano {done.name}</h2>
              <p className="mt-1 text-sm text-muted-foreground">ID {done.user_id} · nagranie {fmtNumber(done.audio_seconds, 1)} s · nagrań wzorcowych: {done.n_embeddings} · PIN ustawiony</p>
              {enrollHints(done.quality_warnings).map((hint) => (
                <p key={hint} className="mt-2 text-sm text-amber-700 dark:text-warning">Zapisano, ale zwróć uwagę. {hint}</p>
              ))}
            </div>
            <div className="flex flex-wrap justify-center gap-2">
              <Button onClick={reset}><UserPlus /> Kolejny użytkownik</Button>
              <Button variant="outline" asChild><Link to="/panel/uzytkownicy">Lista użytkowników</Link></Button>
              <Button variant="outline" asChild><Link to={`/panel/test?user=${done.user_id}`}><FlaskConical /> Tryb testowy</Link></Button>
            </div>
          </CardContent>
        </Card>
      </>
    );
  }

  return (
    <>
      <PageHeader title="Nowy użytkownik" description="Stanowisko rejestracji: nazwa, swobodna wypowiedź, PIN wybrany przez użytkownika." />
      <ol className="mb-6 flex flex-wrap gap-2" aria-label="Kroki rejestracji">
        {STEPS.map((label, i) => (
          <li key={label} aria-current={i === step ? "step" : undefined} className={cn("flex items-center gap-2 rounded-full border px-3 py-1 text-sm", i === step ? "border-primary bg-primary/10 text-primary" : i < step ? "text-foreground" : "text-muted-foreground")}>
            <span className={cn("flex size-5 items-center justify-center rounded-full text-xs", i < step ? "bg-primary text-primary-foreground" : "bg-muted")}>{i < step ? <Check className="size-3" /> : i + 1}</span>
            {label}
          </li>
        ))}
      </ol>
      <Card className="max-w-2xl">
        {step === 0 && (
          <form onSubmit={(e) => { e.preventDefault(); if (name.trim()) setStep(1); }}>
            <CardHeader>
              <CardTitle>Nazwa (pseudonim)</CardTitle>
              <CardDescription>Login użytkownika. Używaj pseudonimów (np. spk02), nie imion i nazwisk.</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-2">
              <Label htmlFor="new-name">Nazwa</Label>
              <Input id="new-name" value={name} onChange={(e) => setName(e.target.value)} maxLength={NAME_MAX} autoFocus autoComplete="off" required />
            </CardContent>
            <CardFooter className="justify-end">
              <Button type="submit" disabled={!name.trim()}>Dalej <ArrowRight /></Button>
            </CardFooter>
          </form>
        )}

        {step === 1 && (
          <>
            <CardHeader>
              <CardTitle>Nagranie swobodnej wypowiedzi</CardTitle>
              <CardDescription>
                Poproś użytkownika, aby mówił naturalnie (np. o swoim dniu)
                {health.data ? `: zalecane ok. ${fmtNumber(health.data.quality_hints.min_seconds_enroll, 0)} s mówienia, minimum ${fmtNumber(health.data.min_enroll_speech_seconds, 0)} s mowy (liczonej bez ciszy i pauz; krótsze nagranie serwer odrzuci)` : ""}. Serwer sprawdza też głośność, przesterowanie, szum i to, czy mówi jedna osoba; wskazówki poniżej są tylko poradą.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              {rec ? (
                <div className="flex flex-col gap-3 rounded-lg border p-4">
                  <p className="font-medium">Nagranie: {fmtNumber(rec.seconds, 1)} s</p>
                  <QualityHints hints={rec.hints} />
                  <Button variant="outline" className="self-start" onClick={() => setRec(null)}><RotateCcw /> Nagraj ponownie</Button>
                </div>
              ) : (
                <AudioRecorder kind="enroll" onComplete={setRec} stopLabel="Zakończ nagranie" />
              )}
            </CardContent>
            <CardFooter className="justify-between">
              <Button variant="outline" onClick={() => setStep(0)}><ArrowLeft /> Wstecz</Button>
              <Button onClick={() => setStep(2)} disabled={!rec}>Dalej <ArrowRight /></Button>
            </CardFooter>
          </>
        )}

        {step === 2 && (
          <form onSubmit={(e) => { e.preventDefault(); if (pinOk) setStep(3); }}>
            <CardHeader>
              <CardTitle>PIN</CardTitle>
              <CardDescription>PIN wpisuje użytkownik. Jest zapasową metodą logowania po wyczerpaniu prób głosowych.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div className="flex flex-col gap-4">
                <div className="flex flex-col gap-2">
                  <Label htmlFor="new-pin">PIN</Label>
                  <Input id="new-pin" type="password" inputMode="numeric" autoComplete="new-password" value={pin} onChange={(e) => setPin(e.target.value.replace(/\D/g, ""))} aria-describedby="pin-rules" autoFocus />
                </div>
                <div className="flex flex-col gap-2">
                  <Label htmlFor="new-pin2">Powtórz PIN</Label>
                  <Input id="new-pin2" type="password" inputMode="numeric" autoComplete="new-password" value={repeat} onChange={(e) => setRepeat(e.target.value.replace(/\D/g, ""))} aria-invalid={repeat.length > 0 && repeat !== pin} />
                  {repeat.length > 0 && repeat !== pin && <p className="text-xs text-destructive">PIN-y nie są takie same.</p>}
                </div>
              </div>
              <div id="pin-rules" className="rounded-lg bg-muted/50 p-4 text-sm">
                <p className="mb-2 font-medium">Zasady PIN-u</p>
                {settings.isPending || !policy ? <Skeleton className="h-20" /> : (
                  <ul className="flex flex-col gap-1.5">
                    {checks.map((c) => (
                      <li key={c.id} className={cn("flex items-center gap-2", c.ok ? "text-success" : "text-muted-foreground")}>
                        {c.ok ? <CircleCheck className="size-4" aria-hidden="true" /> : <CircleX className="size-4" aria-hidden="true" />}
                        <span>{c.label}</span>
                        <span className="sr-only">{c.ok ? "spełnione" : "niespełnione"}</span>
                      </li>
                    ))}
                  </ul>
                )}
                {policy?.reject_common && <p className="mt-2 text-xs text-muted-foreground">Serwer odrzuca też popularne PIN-y i sprawdza wszystkie zasady ponownie.</p>}
              </div>
            </CardContent>
            <CardFooter className="justify-between">
              <Button type="button" variant="outline" onClick={() => setStep(1)}><ArrowLeft /> Wstecz</Button>
              <Button type="submit" disabled={!pinOk}>Dalej <ArrowRight /></Button>
            </CardFooter>
          </form>
        )}

        {step === 3 && rec && (
          <>
            <CardHeader>
              <CardTitle>Potwierdzenie</CardTitle>
              <CardDescription>Serwer obliczy embedding nagrania (audio nie jest zapisywane) i zapisze skrót PIN-u.</CardDescription>
            </CardHeader>
            <CardContent>
              <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
                <dt className="text-muted-foreground">Nazwa</dt><dd className="font-medium">{name.trim()}</dd>
                <dt className="text-muted-foreground">Nagranie</dt><dd>{fmtNumber(rec.seconds, 1)} s{rec.hints.length > 0 && <span className="text-amber-700 dark:text-warning"> · {count(rec.hints.length, WSKAZOWKA)} jakości</span>}</dd>
                <dt className="text-muted-foreground">PIN</dt><dd>{"•".repeat(pin.length)} ({count(pin.length, CYFRA)})</dd>
              </dl>
              {create.isError && <p className="mt-4 text-sm text-destructive" role="alert">{errorMessage(create.error)}</p>}
            </CardContent>
            <CardFooter className="justify-between">
              <Button variant="outline" onClick={() => setStep(2)} disabled={create.isPending}><ArrowLeft /> Wstecz</Button>
              <Button onClick={() => create.mutate()} disabled={create.isPending}>
                {create.isPending ? <Loader2 className="animate-spin" /> : <UserPlus />} Zarejestruj
              </Button>
            </CardFooter>
          </>
        )}
      </Card>
    </>
  );
}
