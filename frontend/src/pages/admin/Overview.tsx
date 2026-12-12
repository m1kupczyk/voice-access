import { useState, type ReactNode } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Activity, KeyRound, Lock, ShieldCheck, Users } from "lucide-react";
import { DailyChart, ScoreHistogram } from "@/components/charts";
import { ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { useHealth } from "@/hooks/useHealth";
import { api } from "@/lib/api";
import { DASHBOARD_DAYS } from "@/lib/constants";
import { fmtPercent } from "@/lib/format";
import { count, DZIEN, KONTO_ZABLOKOWANE } from "@/lib/plural";
import type { DailySource, Rate } from "@/lib/types";

const DAILY_SOURCES: { value: DailySource; label: string; description: string }[] = [
  { value: "login", label: "Logowanie", description: "logowania głosem i PIN-em" },
  { value: "operator", label: "Tryb testowy", description: "próby głosowe z trybu testowego" },
  { value: "all", label: "Wszystkie", description: "wszystkie próby głosowe (także sprzed migracji) i logowania PIN-em" },
];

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

/** Rate KPI: below rate_min_n the headline is "k/n (za mało prób)"; percent and CI stay visible. */
function rateKpi(r: Rate, level: number, minN: number): { value: ReactNode; sub: string } {
  if (!r.n || r.rate === null) return { value: "–", sub: "brak prób" };
  const ci = r.ci ? ` · CI ${fmtPercent(level, 0)}: ${fmtPercent(r.ci[0])} – ${fmtPercent(r.ci[1])}` : "";
  if (r.n < minN) {
    return {
      value: <>{r.k}/{r.n} <span className="text-sm font-normal text-amber-700 dark:text-warning">(za mało prób)</span></>,
      sub: `${fmtPercent(r.rate)}${ci} · minimum n = ${minN}`,
    };
  }
  return { value: fmtPercent(r.rate), sub: `${r.k}/${r.n}${ci}` };
}

export function OverviewPage() {
  // null until the admin picks a source: the API then applies its default (first of auth.daily_sources).
  const [source, setSource] = useState<DailySource | null>(null);
  const stats = useQuery({
    queryKey: ["admin-stats", DASHBOARD_DAYS, source],
    queryFn: () => api.stats(DASHBOARD_DAYS, source),
    refetchInterval: 30_000,
    placeholderData: keepPreviousData,
  });
  const users = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const health = useHealth();

  const err = stats.error ?? users.error;
  if (err) return <ErrorState error={err} onRetry={() => { void stats.refetch(); void users.refetch(); }} />;

  const s = stats.data;
  const today = s?.daily[s.daily.length - 1];
  const todayTotal = today ? today.voice_accepted + today.voice_rejected + today.pin_accepted + today.pin_rejected : 0;
  const locked = users.data?.filter((u) => u.auth_state === "locked").length ?? 0;
  const scenarios = health.data?.scenarios ?? [];
  const shown = source ?? s?.daily_source;
  const src = DAILY_SOURCES.find((d) => d.value === shown);
  const srcLabel = src?.label.toLowerCase() ?? "";

  return (
    <>
      <PageHeader title="Pulpit" description={s ? "Dane operacyjne na żywo. FAR, FRR i EER pochodzą wyłącznie z ewaluacji offline (results/)." : undefined} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
        {!s || !users.data ? (
          Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-28" />)
        ) : (
          <>
            <Kpi title="Użytkownicy" value={users.data.length} sub={count(locked, KONTO_ZABLOKOWANE)} icon={<Users className="size-4" />} />
            <Kpi title={`Próby dziś (${srcLabel})`} value={todayTotal} sub={today ? `głos ${today.voice_accepted + today.voice_rejected} · PIN ${today.pin_accepted + today.pin_rejected}` : undefined} icon={<Activity className="size-4" />} />
            <Kpi title="Akceptacja logowania głosem" {...rateKpi(s.voice_login, s.rate_ci_level, s.rate_min_n)} icon={<ShieldCheck className="size-4" />} />
            <Kpi title="Logowania PIN-em" {...rateKpi(s.logins.pin_fallback_rate, s.rate_ci_level, s.rate_min_n)} icon={<KeyRound className="size-4" />} />
            <Kpi title="Blokady kont" value={s.lockouts} sub={`wymaganie PIN-u: ${s.pin_required}`} icon={<Lock className="size-4" />} />
          </>
        )}
      </div>
      <div className="mt-6 grid gap-6 xl:grid-cols-2">
        <Card className="xl:col-span-2">
          <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
            <div className="flex flex-col gap-1.5">
              <CardTitle>Próby dziennie według wyniku</CardTitle>
              <CardDescription>Ostatnie {count(DASHBOARD_DAYS, DZIEN)}{src ? `: ${src.description}` : ""}.</CardDescription>
            </div>
            <div role="group" aria-label="Źródło prób na wykresie" className="inline-flex shrink-0 rounded-md border p-0.5">
              {DAILY_SOURCES.map((d) => (
                <Button key={d.value} size="sm" variant={d.value === shown ? "secondary" : "ghost"} className="h-7" aria-pressed={d.value === shown} onClick={() => { if (d.value !== shown) setSource(d.value); }}>
                  {d.label}
                </Button>
              ))}
            </div>
          </CardHeader>
          <CardContent className={stats.isPlaceholderData ? "opacity-60" : undefined}>
            {s ? <DailyChart data={s.daily} showPin={shown !== "operator"} /> : <Skeleton className="h-72" />}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Weryfikacja mówcy: rozkład wyniku</CardTitle>
            <CardDescription>Podobieństwo kosinusowe ECAPA według scenariusza; linia: próg decyzji.</CardDescription>
          </CardHeader>
          <CardContent>
            {s ? <ScoreHistogram hist={s.histograms.speaker_score} threshold={s.thresholds.speaker} scenarios={scenarios} label="Histogram wyniku mówcy z progiem decyzji" /> : <Skeleton className="h-72" />}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Detekcja odtworzenia: rozkład wyniku CM</CardTitle>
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
