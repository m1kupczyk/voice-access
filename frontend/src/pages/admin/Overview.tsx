import { useQuery } from "@tanstack/react-query";
import { Activity, KeyRound, Lock, ShieldCheck, Users } from "lucide-react";
import type { ReactNode } from "react";
import { DailyChart, ScoreHistogram } from "@/components/charts";
import { ErrorState, PageHeader } from "@/components/States";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useHealth } from "@/hooks/useHealth";
import { api } from "@/lib/api";
import { DASHBOARD_DAYS } from "@/lib/constants";
import { fmtPercent } from "@/lib/format";
import type { Rate } from "@/lib/types";

function Kpi({ title, value, sub, icon }: { title: string; value: ReactNode; sub?: ReactNode; icon: ReactNode }) {
  return (
    <Card>
      <CardContent className="flex flex-col gap-1 p-5">
        <div className="flex items-center justify-between text-sm text-muted-foreground">
          <span>{title}</span>
          <span aria-hidden="true">{icon}</span>
        </div>
        <div className="text-3xl font-semibold tracking-tight tabular-nums">{value}</div>
        {sub && <div className="text-xs text-muted-foreground">{sub}</div>}
      </CardContent>
    </Card>
  );
}

function rateSub(r: Rate, level: number): string {
  if (!r.n || !r.ci) return "brak danych";
  return `${r.k}/${r.n} · CI ${fmtPercent(level, 0)}: ${fmtPercent(r.ci[0])} – ${fmtPercent(r.ci[1])}`;
}

export function OverviewPage() {
  const stats = useQuery({ queryKey: ["admin-stats", DASHBOARD_DAYS], queryFn: () => api.stats(DASHBOARD_DAYS), refetchInterval: 30_000 });
  const users = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const health = useHealth();

  const err = stats.error ?? users.error;
  if (err) return <ErrorState error={err} onRetry={() => { void stats.refetch(); void users.refetch(); }} />;

  const s = stats.data;
  const today = s?.daily[s.daily.length - 1];
  const todayTotal = today ? today.voice_accepted + today.voice_rejected + today.pin_accepted + today.pin_rejected : 0;
  const locked = users.data?.filter((u) => u.auth_state === "locked").length ?? 0;
  const scenarios = health.data?.scenarios ?? [];

  return (
    <>
      <PageHeader title="Pulpit" description={s ? "Dane operacyjne na żywo. FAR, FRR i EER pochodzą wyłącznie z ewaluacji offline (results/)." : undefined} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
        {!s || !users.data ? (
          Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-28" />)
        ) : (
          <>
            <Kpi title="Użytkownicy" value={users.data.length} sub={`zablokowanych: ${locked}`} icon={<Users className="size-4" />} />
            <Kpi title="Próby dziś" value={todayTotal} sub={today ? `głos ${today.voice_accepted + today.voice_rejected} · PIN ${today.pin_accepted + today.pin_rejected}` : undefined} icon={<Activity className="size-4" />} />
            <Kpi title="Akceptacja logowania głosem" value={fmtPercent(s.voice_login.rate)} sub={rateSub(s.voice_login, s.rate_ci_level)} icon={<ShieldCheck className="size-4" />} />
            <Kpi title="Logowania PIN-em" value={fmtPercent(s.logins.pin_fallback_rate.rate)} sub={rateSub(s.logins.pin_fallback_rate, s.rate_ci_level)} icon={<KeyRound className="size-4" />} />
            <Kpi title="Blokady kont" value={s.lockouts} sub={`wymaganie PIN-u: ${s.pin_required}`} icon={<Lock className="size-4" />} />
          </>
        )}
      </div>
      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <Card className="xl:col-span-2">
          <CardHeader>
            <CardTitle>Próby dziennie według wyniku</CardTitle>
            <CardDescription>Ostatnie {DASHBOARD_DAYS} dni: próby głosowe (logowanie i tryb testowy) oraz logowania PIN-em.</CardDescription>
          </CardHeader>
          <CardContent>{s ? <DailyChart data={s.daily} /> : <Skeleton className="h-72" />}</CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Rozkład wyniku mówcy</CardTitle>
            <CardDescription>Podobieństwo kosinusowe ECAPA według scenariusza; linia: próg decyzji.</CardDescription>
          </CardHeader>
          <CardContent>
            {s ? <ScoreHistogram hist={s.histograms.speaker_score} threshold={s.thresholds.speaker} scenarios={scenarios} label="Histogram wyniku mówcy z progiem decyzji" /> : <Skeleton className="h-72" />}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Rozkład wyniku detekcji odtworzenia</CardTitle>
            <CardDescription>Wynik CM (wyższy = nagranie na żywo) według scenariusza; linia: próg CM.</CardDescription>
          </CardHeader>
          <CardContent>
            {s ? <ScoreHistogram hist={s.histograms.cm_score} threshold={s.thresholds.cm} scenarios={scenarios} label="Histogram wyniku CM z progiem" /> : <Skeleton className="h-72" />}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
