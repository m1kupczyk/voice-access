import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, AudioLines, ChevronLeft, ChevronRight, History, KeyRound, Loader2, LogOut, Mic, RotateCcw, Send, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { AudioRecorder, QualityHints } from "@/components/AudioRecorder";
import { EmptyState, ErrorState } from "@/components/States";
import { UserLayout } from "@/components/UserLayout";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useHealth } from "@/hooks/useHealth";
import type { Recording } from "@/hooks/useRecorder";
import { api, ApiError } from "@/lib/api";
import { TONE_BADGE } from "@/lib/colors";
import { REQUEST_KIND_PL, REQUEST_STATUS_PL, REQUEST_STATUS_TONE, requestNote } from "@/lib/enrollRequests";
import { errorMessage, isUnauthorized, loginFailure } from "@/lib/errors";
import { fmtNumber, fmtTime, LOGGED_IN_PL, METHOD_PL } from "@/lib/format";
import { pinHint } from "@/lib/pinRules";
import { attemptsLeft, count, failedAttempts, GLOSOWA, PROBA } from "@/lib/plural";
import type { Me } from "@/lib/types";

const HISTORY_PAGE = 10;

export function DashboardPage() {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, retry: false });
  const navigate = useNavigate();
  const qc = useQueryClient();
  const logout = useMutation({
    mutationFn: api.logout,
    onSettled: () => {
      qc.removeQueries({ queryKey: ["me"] });
      qc.removeQueries({ queryKey: ["my-attempts"] });
      qc.removeQueries({ queryKey: ["my-enroll-requests"] });
      navigate("/");
    },
  });

  if (me.isError && isUnauthorized(me.error)) return <Navigate to="/" replace />;

  return (
    <UserLayout
      actions={
        me.data && (
          <Button variant="ghost" size="sm" onClick={() => logout.mutate()} disabled={logout.isPending}>
            <LogOut /> Wyloguj
          </Button>
        )
      }
    >
      {me.isPending ? (
        <div className="flex flex-col gap-4">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-48 w-full" />
        </div>
      ) : me.isError ? (
        <ErrorState error={me.error} onRetry={() => me.refetch()} />
      ) : (
        <div className="flex flex-col gap-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Witaj, {me.data.name}</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              {LOGGED_IN_PL[me.data.method] ?? me.data.method} · sesja ważna do {fmtTime(me.data.expires_at)}
            </p>
          </div>
          {me.data.method === "pin" && <PinSessionNotice />}
          <SinceLastLogin me={me.data} />
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_22rem] [&>*]:min-w-0">
            <AccessHistory />
            {me.data.method === "pin" ? <ChangePinUnavailable /> : <ChangePin onLocked={() => navigate("/")} />}
          </div>
          <VoiceTemplateRequests onSessionEnded={() => navigate("/")} />
        </div>
      )}
    </UserLayout>
  );
}

/** Why a session opened with a PIN can do less; the server enforces it (docs/SECURITY.md). */
function PinSessionNotice() {
  return (
    <p className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">
      <KeyRound className="mt-0.5 size-4 shrink-0 text-amber-700 dark:text-warning" aria-hidden="true" />
      <span>
        Ta sesja jest krótsza i ma ograniczone uprawnienia, bo PIN nie potwierdza, że to Ty: może go użyć każdy, kto go pozna.
        Zmiana PIN-u i wnioski o wzorzec głosu wymagają zalogowania głosem. Jeśli logowanie głosem się nie udaje, zgłoś się do administratora.
      </span>
    </p>
  );
}

function ChangePinUnavailable() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><KeyRound className="size-4" aria-hidden="true" /> Zmiana PIN-u</CardTitle>
        <CardDescription>Dostępna tylko po zalogowaniu głosem. Nowy PIN może też ustawić administrator.</CardDescription>
      </CardHeader>
    </Card>
  );
}

/** Failed logins between the previous and this login (count only, no scores or reasons). */
function SinceLastLogin({ me }: { me: Me }) {
  const n = me.failed_since_last_login;
  if (n === null || n === undefined) return null;
  const prev = me.previous_login_at ? ` Poprzednie logowanie: ${fmtTime(me.previous_login_at)}.` : "";
  if (n === 0) {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <ShieldCheck className="size-4 text-success" aria-hidden="true" /> Od ostatniego logowania nie było nieudanych prób.{prev}
      </p>
    );
  }
  return (
    <p className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-700 dark:text-warning" aria-hidden="true" />
      <span>Od ostatniego logowania {failedAttempts(n)} logowania.{prev} Jeśli to nie Ty, {me.method === "pin" ? "" : "zmień PIN i "}powiadom administratora.</span>
    </p>
  );
}

function AccessHistory() {
  const [page, setPage] = useState(0);
  const q = useQuery({
    queryKey: ["my-attempts", page],
    queryFn: () => api.myAttempts(HISTORY_PAGE, page * HISTORY_PAGE),
    placeholderData: keepPreviousData,
  });
  const pages = q.data ? Math.max(1, Math.ceil(q.data.total / HISTORY_PAGE)) : 1;
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><History className="size-4" aria-hidden="true" /> Historia dostępu</CardTitle>
        <CardDescription>Twoje próby logowania (głos i PIN).</CardDescription>
      </CardHeader>
      <CardContent>
        {q.isPending ? (
          <div className="flex flex-col gap-2">{Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-9 w-full" />)}</div>
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : q.data.items.length === 0 ? (
          <EmptyState title="Brak prób logowania" />
        ) : (
          <>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Czas</TableHead>
                  <TableHead>Metoda</TableHead>
                  <TableHead>Wynik</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.items.map((a) => (
                  <TableRow key={a.id}>
                    <TableCell className="tabular-nums">{fmtTime(a.created_at)}</TableCell>
                    <TableCell>{METHOD_PL[a.method]}</TableCell>
                    <TableCell>
                      <Badge variant={a.granted ? "success" : "destructive"}>{a.granted ? "Przyznany" : "Odmówiony"}</Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <div className="mt-3 flex items-center justify-between text-sm text-muted-foreground">
              <span>Strona {page + 1} z {pages} · {count(q.data.total, PROBA)}</span>
              <div className="flex gap-1">
                <Button variant="outline" size="icon" onClick={() => setPage((p) => p - 1)} disabled={page === 0} aria-label="Poprzednia strona"><ChevronLeft /></Button>
                <Button variant="outline" size="icon" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages} aria-label="Następna strona"><ChevronRight /></Button>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

function ChangePin({ onLocked }: { onLocked: () => void }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeat, setRepeat] = useState("");
  const [error, setError] = useState<string | null>(null);
  const qc = useQueryClient();
  const health = useHealth();
  const hint = health.data ? pinHint(health.data.pin_policy) : null;
  const m = useMutation({
    mutationFn: () => api.changePin(current, next),
    onSuccess: () => {
      toast.success("PIN został zmieniony.");
      setCurrent("");
      setNext("");
      setRepeat("");
      setError(null);
    },
    onError: (e) => {
      const f = loginFailure(e);
      if (f?.next_step === "locked") {
        toast.error("Konto zostało zablokowane po zbyt wielu błędnych PIN-ach.");
        qc.removeQueries({ queryKey: ["me"] });
        onLocked();
        return;
      }
      const left = e instanceof ApiError ? e.body.attempts_remaining : undefined;
      setError(typeof left === "number" ? `Nieprawidłowy obecny PIN. ${attemptsLeft(left)}.` : errorMessage(e));
    },
  });
  const mismatch = repeat.length > 0 && next !== repeat;
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (next !== repeat) return;
    m.mutate();
  };
  const digitsOnly = (v: string) => v.replace(/\D/g, "");
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><KeyRound className="size-4" aria-hidden="true" /> Zmiana PIN-u</CardTitle>
        <CardDescription>PIN służy jako zapasowa metoda logowania. Błędny obecny PIN liczy się jako nieudana próba.</CardDescription>
      </CardHeader>
      <CardContent>
        <form className="flex flex-col gap-4" onSubmit={onSubmit}>
          <div className="flex flex-col gap-2">
            <Label htmlFor="cur-pin">Obecny PIN</Label>
            <Input id="cur-pin" type="password" inputMode="numeric" autoComplete="current-password" value={current} onChange={(e) => setCurrent(digitsOnly(e.target.value))} required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="new-pin">Nowy PIN</Label>
            <Input id="new-pin" type="password" inputMode="numeric" autoComplete="new-password" value={next} onChange={(e) => setNext(digitsOnly(e.target.value))} required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="rep-pin">Powtórz nowy PIN</Label>
            <Input id="rep-pin" type="password" inputMode="numeric" autoComplete="new-password" value={repeat} onChange={(e) => setRepeat(digitsOnly(e.target.value))} aria-invalid={mismatch} aria-describedby="pin-help" required />
          </div>
          {(mismatch || hint) && (
            <p id="pin-help" className="text-xs text-muted-foreground">
              {mismatch ? <span className="text-destructive">PIN-y nie są takie same.</span> : hint}
            </p>
          )}
          {error && <p className="text-sm text-destructive" role="alert">{error}</p>}
          <Button type="submit" disabled={m.isPending || !current || !next || mismatch}>
            {m.isPending && <Loader2 className="animate-spin" />} Zmień PIN
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}

/** Own enrollment requests (voice session only): add a voice sample or ask for re-enrollment in person. */
function VoiceTemplateRequests({ onSessionEnded }: { onSessionEnded: () => void }) {
  const q = useQuery({ queryKey: ["my-enroll-requests"], queryFn: api.myEnrollRequests });
  const health = useHealth();
  const qc = useQueryClient();
  const [recording, setRecording] = useState(false);
  const [rec, setRec] = useState<Recording | null>(null);
  const [askReenroll, setAskReenroll] = useState(false);
  const done = () => {
    setRecording(false);
    setRec(null);
    setAskReenroll(false);
    void qc.invalidateQueries({ queryKey: ["my-enroll-requests"] });
  };
  const sample = useMutation({
    mutationFn: () => api.requestSample(rec!.blob),
    onSuccess: (r) => {
      if (r.status === "pending") {
        toast.success("Wniosek wysłany. Administrator zdecyduje o dopisaniu próbki.");
        done();
        return;
      }
      // Rejected: a failed voice attempt (generic message, no reason), as for a refused login.
      if (r.next_step && r.next_step !== "voice") {
        toast.error("Próbka nie została przyjęta. Wykorzystano limit prób głosowych: zaloguj się ponownie PIN-em.");
        qc.removeQueries({ queryKey: ["me"] });
        onSessionEnded();
        return;
      }
      const left = typeof r.attempts_remaining === "number" ? ` ${attemptsLeft(r.attempts_remaining, GLOSOWA)}.` : "";
      toast.error(`Próbka nie została przyjęta.${left}`);
      done();
    },
  });
  const reenroll = useMutation({
    mutationFn: api.requestReenroll,
    onSuccess: () => {
      toast.success("Wniosek wysłany. Zgłoś się do administratora, który zarejestruje Twój głos ponownie.");
      done();
    },
  });
  const d = q.data;
  const blocked = !!d?.pending;
  const minSpeech = health.data ? ` Potrzeba co najmniej ${fmtNumber(health.data.min_enroll_speech_seconds, 0)} s mowy (bez ciszy i pauz).` : "";
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><AudioLines className="size-4" aria-hidden="true" /> Wzorzec głosu</CardTitle>
        <CardDescription>
          Jeśli logowanie głosem często się nie udaje, możesz dograć próbkę albo poprosić o ponowną rejestrację. Każdy wniosek zatwierdza administrator
          {d ? `; niezatwierdzony wygasa po ${fmtNumber(d.expire_hours, 0)} h` : ""}. Nagrania nie są przechowywane.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {q.isPending ? (
          <Skeleton className="h-24 w-full" />
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : (
          <>
            {d!.pending && (
              <p className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">
                <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-700 dark:text-warning" aria-hidden="true" />
                <span>
                  {REQUEST_KIND_PL[d!.pending.kind]}: wniosek z {fmtTime(d!.pending.created_at)} oczekuje na decyzję (ważny do {fmtTime(d!.pending.expires_at)}).
                  {d!.pending.kind === "reenroll" && " Zgłoś się osobiście do administratora przy stanowisku."}
                </span>
              </p>
            )}
            {!d!.can_request ? (
              <p className="text-sm text-muted-foreground">Wnioski można składać tylko po zalogowaniu głosem. Jeśli to niemożliwe, zgłoś się do administratora przy stanowisku.</p>
            ) : (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 [&>*]:min-w-0">
              <div className="flex flex-col gap-3 rounded-lg border p-4">
                <p className="font-medium">Dograj próbkę</p>
                {!recording ? (
                  <>
                    <p className="text-sm text-muted-foreground">Nagraj swobodną wypowiedź. Musi przejść te same kontrole co logowanie głosem (bez cyfr); inaczej wniosek zostanie od razu odrzucony, a próba liczy się jak nieudane logowanie głosem.{minSpeech} Limit wniosków na dobę: {d!.max_per_day}.</p>
                    <Button variant="outline" className="self-start" onClick={() => setRecording(true)} disabled={blocked}><Mic /> Dograj próbkę</Button>
                  </>
                ) : rec ? (
                  <>
                    <p className="text-sm">Nagranie: {fmtNumber(rec.seconds, 1)} s</p>
                    <QualityHints hints={rec.hints} />
                    {sample.isError && <p className="text-sm text-destructive" role="alert">{errorMessage(sample.error)}</p>}
                    <div className="flex flex-wrap gap-2">
                      <Button onClick={() => sample.mutate()} disabled={sample.isPending}>
                        {sample.isPending ? <Loader2 className="animate-spin" /> : <Send />} Wyślij wniosek
                      </Button>
                      <Button variant="outline" onClick={() => { setRec(null); sample.reset(); }} disabled={sample.isPending}><RotateCcw /> Nagraj ponownie</Button>
                      <Button variant="ghost" onClick={() => { setRecording(false); setRec(null); sample.reset(); }} disabled={sample.isPending}>Anuluj</Button>
                    </div>
                  </>
                ) : (
                  <>
                    <AudioRecorder kind="enroll" onComplete={setRec} stopLabel="Zakończ nagranie" />
                    <Button variant="ghost" className="self-start" onClick={() => setRecording(false)}>Anuluj</Button>
                  </>
                )}
              </div>
              <div className="flex flex-col gap-3 rounded-lg border p-4">
                <p className="font-medium">Ponowna rejestracja</p>
                <p className="text-sm text-muted-foreground">Bez nagrania: administrator zarejestruje Twój głos od nowa przy stanowisku, po potwierdzeniu tożsamości. Zgłoś się osobiście.</p>
                {askReenroll ? (
                  <div className="flex flex-wrap gap-2">
                    <Button onClick={() => reenroll.mutate()} disabled={reenroll.isPending}>
                      {reenroll.isPending ? <Loader2 className="animate-spin" /> : <Send />} Potwierdź wniosek
                    </Button>
                    <Button variant="ghost" onClick={() => { setAskReenroll(false); reenroll.reset(); }} disabled={reenroll.isPending}>Anuluj</Button>
                  </div>
                ) : (
                  <Button variant="outline" className="self-start" onClick={() => setAskReenroll(true)} disabled={blocked}><RotateCcw /> Poproś o ponowną rejestrację</Button>
                )}
                {reenroll.isError && <p className="text-sm text-destructive" role="alert">{errorMessage(reenroll.error)}</p>}
              </div>
            </div>
            )}
            {d!.items.length > 0 && (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Złożono</TableHead>
                    <TableHead>Rodzaj</TableHead>
                    <TableHead>Status</TableHead>
                    <TableHead>Uwagi</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {d!.items.map((r) => (
                    <TableRow key={r.id}>
                      <TableCell className="tabular-nums">{fmtTime(r.created_at)}</TableCell>
                      <TableCell>{REQUEST_KIND_PL[r.kind]}</TableCell>
                      <TableCell>
                        <Badge variant={TONE_BADGE[REQUEST_STATUS_TONE[r.status]]}>{REQUEST_STATUS_PL[r.status]}</Badge>
                        {r.decided_at && <span className="ml-2 text-xs text-muted-foreground tabular-nums">{fmtTime(r.decided_at)}</span>}
                      </TableCell>
                      <TableCell className="text-sm whitespace-normal">{requestNote(r.note) ?? "–"}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
