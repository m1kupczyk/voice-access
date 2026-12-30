import { useState } from "react";
import { useSearchParams } from "react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CircleCheck, CircleX, Info, ListRestart, Loader2, RefreshCw, ShieldCheck, ShieldX } from "lucide-react";
import { toast } from "sonner";
import { AudioRecorder } from "@/components/AudioRecorder";
import { CheckBadges } from "@/components/CheckBadges";
import { ChallengeDigits } from "@/components/ChallengeDigits";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { useCountdown } from "@/hooks/useCountdown";
import type { Recording } from "@/hooks/useRecorder";
import { useHealth } from "@/hooks/useHealth";
import { api } from "@/lib/api";
import { TEST_SERIES_KEY } from "@/lib/constants";
import { errorMessage } from "@/lib/errors";
import { fmtNumber, fmtTime, SCENARIO_PL } from "@/lib/format";
import { reportTiming } from "@/lib/timing";
import type { OperatorChallenge, VerifyResult } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Active extends OperatorChallenge {
  deadline: number;
  scenario: string;
}

export function TestModePage() {
  const [params] = useSearchParams();
  const users = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const health = useHealth();
  const qc = useQueryClient();
  const [userId, setUserId] = useState<string>(params.get("user") ?? "");
  const [scenario, setScenario] = useState<string>("");
  const [active, setActive] = useState<Active | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [error, setError] = useState<unknown>(null);
  const scen = scenario || health.data?.scenarios[0] || "";

  const getChallenge = async () => {
    setBusy(true);
    setResult(null);
    setError(null);
    try {
      const ch = await api.operatorChallenge(Number(userId));
      setActive({ ...ch, deadline: Date.now() / 1000 + ch.ttl_seconds, scenario: scen });
    } catch (e) {
      toast.error(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onRecording = async (rec: Recording) => {
    if (!active) return;
    setBusy(true);
    const sentAt = performance.now();
    try {
      const r = await api.operatorVerify(active.user_id, active.nonce, active.scenario, rec.blob);
      const answeredAt = performance.now();
      setResult(r);
      void reportTiming(active.nonce, rec, sentAt, answeredAt);
      void qc.invalidateQueries({ queryKey: ["test-series"] });
      void qc.invalidateQueries({ queryKey: ["admin-stats"] });
      void qc.invalidateQueries({ queryKey: ["admin-attempts"] });
    } catch (e) {
      setError(e);
    } finally {
      setActive(null);
      setBusy(false);
    }
  };

  if (users.isError) return <ErrorState error={users.error} onRetry={() => users.refetch()} />;

  return (
    <>
      <PageHeader title="Tryb testowy" description="Konsola operatora testów na żywo: wyzwanie, nagranie i pełny wynik trzech kontroli z wynikami punktowymi." />
      <p className="mb-6 flex max-w-3xl gap-2 rounded-md border bg-muted/40 p-3 text-sm text-muted-foreground">
        <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
        Próby z tego widoku nie zmieniają liczników logowania ani blokad i są zapisywane ze źródłem „tryb testowy” (live_stats). Etykieta scenariusza służy wyłącznie statystykom i nie wpływa na decyzję.
      </p>
      <div className="grid gap-6 xl:grid-cols-[22rem_1fr]">
        <div className="flex flex-col gap-6 self-start">
        <Card>
          <CardHeader>
            <CardTitle>Parametry próby</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            {users.isPending || health.isPending ? <Skeleton className="h-32" /> : users.data.length === 0 ? (
              <EmptyState title="Brak użytkowników">Najpierw zarejestruj użytkownika.</EmptyState>
            ) : (
              <>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="t-user">Użytkownik</Label>
                  <Select value={userId} onValueChange={(v) => { setUserId(v); setActive(null); }}>
                    <SelectTrigger id="t-user"><SelectValue placeholder="Wybierz użytkownika" /></SelectTrigger>
                    <SelectContent>{users.data.map((u) => <SelectItem key={u.id} value={String(u.id)}>{u.name} (#{u.id})</SelectItem>)}</SelectContent>
                  </Select>
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label htmlFor="t-scen">Scenariusz (tylko statystyki)</Label>
                  <Select value={scen} onValueChange={setScenario}>
                    <SelectTrigger id="t-scen"><SelectValue /></SelectTrigger>
                    <SelectContent>{(health.data?.scenarios ?? []).map((s) => <SelectItem key={s} value={s}>{SCENARIO_PL[s] ?? s}</SelectItem>)}</SelectContent>
                  </Select>
                </div>
                <Button onClick={getChallenge} disabled={!userId || busy}>
                  {busy && !active ? <Loader2 className="animate-spin" /> : <RefreshCw />} Pobierz cyfry
                </Button>
              </>
            )}
          </CardContent>
        </Card>
        {userId && <SeriesProgress userId={Number(userId)} />}
        </div>
        <div className="flex flex-col gap-6">
          {active && <ChallengeCard active={active} onRecording={onRecording} busy={busy} />}
          {busy && active && (
            <Card><CardContent className="flex items-center gap-3 p-5" role="status"><Loader2 className="animate-spin" /> Weryfikacja…</CardContent></Card>
          )}
          {error !== null && <ErrorState error={error} />}
          {result && <ResultCard r={result} />}
          {!active && !result && error === null && <EmptyState title="Wybierz użytkownika i pobierz cyfry">Wynik pojawi się tutaj.</EmptyState>}
        </div>
      </div>
    </>
  );
}

/** Series start in localStorage; default: local midnight today. */
function useSeriesSince(): [number, () => void] {
  const [since, setSince] = useState<number>(() => {
    const v = Number(localStorage.getItem(TEST_SERIES_KEY));
    if (Number.isFinite(v) && v > 0) return v;
    const d = new Date();
    d.setHours(0, 0, 0, 0);
    return d.getTime() / 1000;
  });
  const reset = () => {
    const now = Date.now() / 1000;
    localStorage.setItem(TEST_SERIES_KEY, String(now));
    setSince(now);
  };
  return [since, reset];
}

/** Scored operator attempts per scenario since the series start vs targets (auth.test_series.targets). */
function SeriesProgress({ userId }: { userId: number }) {
  const [since, reset] = useSeriesSince();
  const q = useQuery({ queryKey: ["test-series", userId, since], queryFn: () => api.testSeries(userId, since) });
  return (
    <Card>
      <CardHeader>
        <CardTitle>Postęp serii</CardTitle>
        <CardDescription>Ocenione próby z trybu testowego od {fmtTime(since)}; wygasłe się nie liczą. Cele z config.yaml.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {q.isError ? <ErrorState error={q.error} onRetry={() => q.refetch()} /> : !q.data ? <Skeleton className="h-28" /> : (
          <ul className="flex flex-col gap-3">
            {Object.entries(q.data.counts).map(([s, n]) => {
              const target = q.data.targets[s] ?? 0;
              const done = target > 0 && n >= target;
              return (
                <li key={s} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between text-sm">
                    <span>{SCENARIO_PL[s] ?? s}</span>
                    <span className={cn("flex items-center gap-1 tabular-nums", done ? "text-success" : "text-muted-foreground")}>
                      {done && <CircleCheck className="size-3.5" aria-hidden="true" />}
                      {target > 0 ? `${n} / ${target}` : `${n} (bez celu)`}
                    </span>
                  </div>
                  {target > 0 && (
                    <div className="h-1.5 overflow-hidden rounded-full bg-muted" role="progressbar" aria-label={SCENARIO_PL[s] ?? s} aria-valuemin={0} aria-valuemax={target} aria-valuenow={Math.min(n, target)}>
                      <div className={cn("h-full rounded-full", done ? "bg-success" : "bg-primary")} style={{ width: `${Math.min(100, (100 * n) / target)}%` }} />
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
        <Button variant="outline" size="sm" className="self-start" onClick={reset}><ListRestart /> Nowa seria (od teraz)</Button>
      </CardContent>
    </Card>
  );
}

function ChallengeCard({ active, onRecording, busy }: { active: Active; onRecording: (r: Recording) => void; busy: boolean }) {
  const left = useCountdown(active.deadline) ?? 0;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Wyzwanie dla #{active.user_id}</CardTitle>
        <CardDescription>Scenariusz: {SCENARIO_PL[active.scenario] ?? active.scenario}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-6">
        <ChallengeDigits digits={active.digits} deadline={active.deadline} ttl={active.ttl_seconds} />
        <AudioRecorder kind="challenge" onComplete={onRecording} disabled={busy || left <= 0} stopLabel="Zatrzymaj i zweryfikuj" />
      </CardContent>
    </Card>
  );
}

function Check({ title, ok, children }: { title: string; ok: boolean; children: React.ReactNode }) {
  return (
    <div className={cn("flex flex-col gap-2 rounded-lg border p-4", ok ? "border-success/40" : "border-destructive/40")}>
      <div className="flex items-center justify-between">
        <span className="font-medium">{title}</span>
        <span className={cn("flex items-center gap-1 text-sm font-medium", ok ? "text-success" : "text-destructive")}>
          {ok ? <CircleCheck className="size-4" aria-hidden="true" /> : <CircleX className="size-4" aria-hidden="true" />} {ok ? "zaliczona" : "niezaliczona"}
        </span>
      </div>
      <div className="text-sm text-muted-foreground">{children}</div>
    </div>
  );
}

function ResultCard({ r }: { r: VerifyResult }) {
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-3">
          <div className={cn("flex size-11 items-center justify-center rounded-full", r.accepted ? "bg-success/15 text-success" : "bg-destructive/10 text-destructive")}>
            {r.accepted ? <ShieldCheck className="size-6" aria-hidden="true" /> : <ShieldX className="size-6" aria-hidden="true" />}
          </div>
          <div>
            <CardTitle className="text-xl">{r.accepted ? "Dostęp przyznany" : "Dostęp odmówiony"}</CardTitle>
            <CardDescription className="flex flex-wrap items-center gap-2">
              Próba #{r.attempt_id} · {SCENARIO_PL[r.scenario] ?? r.scenario}
              <CheckBadges checks={{ speaker: r.speaker.score_ok, digits: r.asr.digits_ok, cm: r.replay.enabled ? r.replay.cm_ok : null }} />
            </CardDescription>
          </div>
        </div>
      </CardHeader>
      <CardContent className="grid gap-3 lg:grid-cols-3">
        <Check title="Detekcja odtworzenia (CM)" ok={r.replay.cm_ok}>
          {r.replay.enabled ? (
            <>Wynik <span className="font-mono text-foreground">{fmtNumber(r.replay.score)}</span> (próg {fmtNumber(r.replay.threshold)}; ≥ próg = na żywo)</>
          ) : "Wyłączona w konfiguracji."}
        </Check>
        <Check title="Cyfry (ASR)" ok={r.asr.digits_ok}>
          Oczekiwane <span className="font-mono text-foreground">{r.asr.expected}</span>, rozpoznane <span className="font-mono text-foreground">{r.asr.recognized || "–"}</span>
          <br />Tekst: „{r.asr.text || "–"}” · {fmtNumber(r.asr.latency_s, 2)} s
        </Check>
        <Check title="Weryfikacja mówcy" ok={r.speaker.score_ok}>
          Wynik <span className="font-mono text-foreground">{fmtNumber(r.speaker.score)}</span> (próg {fmtNumber(r.speaker.threshold)}) · {fmtNumber(r.speaker.latency_s, 2)} s
        </Check>
      </CardContent>
    </Card>
  );
}
