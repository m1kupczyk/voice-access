import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Download, Loader2, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { CheckBadges } from "@/components/CheckBadges";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { useHealth } from "@/hooks/useHealth";
import { api } from "@/lib/api";
import { PAGE_SIZES } from "@/lib/constants";
import { downloadText, toCsv } from "@/lib/csv";
import { errorMessage } from "@/lib/errors";
import { checksOfRow } from "@/lib/checks";
import { TONE_BADGE } from "@/lib/colors";
import { fmtNumber, fmtTime, SCENARIO_PL, sourceLabel, SOURCE_PL } from "@/lib/format";
import { count, PROBA } from "@/lib/plural";
import type { AttemptRow } from "@/lib/types";

const ALL = "all";

/** Pinned first column: stays visible while the table scrolls horizontally. */
const STICKY = "sticky left-0 z-10 bg-card shadow-[1px_0_0_var(--border)]";
const STICKY_ROW_HOVER = "group-hover:bg-[color-mix(in_oklch,var(--muted)_50%,var(--card))]";

interface Filters {
  kind: string;
  user_id: string;
  accepted: string;
  scenario: string;
  source: string;
  from: string;
  to: string;
}

const EMPTY: Filters = { kind: ALL, user_id: ALL, accepted: ALL, scenario: ALL, source: ALL, from: "", to: "" };

/** Local calendar day (yyyy-mm-dd) -> Unix seconds at local midnight. */
function dayStart(iso: string, plusDays = 0): number | undefined {
  if (!iso) return undefined;
  const [y, m, d] = iso.split("-").map(Number);
  return new Date(y ?? 1970, (m ?? 1) - 1, (d ?? 1) + plusDays).getTime() / 1000;
}

function toQuery(f: Filters) {
  return {
    kind: f.kind === ALL ? undefined : f.kind,
    user_id: f.user_id === ALL ? undefined : f.user_id,
    accepted: f.accepted === ALL ? undefined : f.accepted,
    scenario: f.scenario === ALL ? undefined : f.scenario,
    source: f.source === ALL ? undefined : f.source,
    since: dayStart(f.from),
    until: dayStart(f.to, 1),
  };
}

const CSV_COLUMNS: (keyof AttemptRow)[] = [
  "kind", "id", "user_id", "user_name", "created_at", "accepted", "scenario", "source", "reject_reason", "event",
  "expected", "recognized", "digits_ok", "score", "threshold", "score_ok", "cm_score", "cm_threshold", "cm_ok", "latency_s", "git_commit",
];

export function AttemptsPage() {
  const [filters, setFilters] = useState<Filters>(EMPTY);
  const [page, setPage] = useState(0);
  const [size, setSize] = useState<number>(PAGE_SIZES[0]);
  const [exporting, setExporting] = useState(false);
  const health = useHealth();
  const users = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const query = toQuery(filters);
  const q = useQuery({
    queryKey: ["admin-attempts", query, page, size],
    queryFn: () => api.attempts({ ...query, limit: size, offset: page * size }),
    placeholderData: keepPreviousData,
  });

  const set = (k: keyof Filters) => (v: string) => {
    setFilters((f) => ({ ...f, [k]: v }));
    setPage(0);
  };
  const pages = q.data ? Math.max(1, Math.ceil(q.data.total / size)) : 1;

  /** All rows matching the filters, paged with the server's default page size. */
  const exportCsv = async () => {
    setExporting(true);
    try {
      const rows: AttemptRow[] = [];
      for (;;) {
        const p = await api.attempts({ ...query, offset: rows.length });
        rows.push(...p.items);
        if (!p.items.length || rows.length >= p.total) break;
      }
      const out = rows.map((r) => ({ ...r, created_at: new Date(r.created_at * 1000).toISOString() }));
      downloadText(`proby_${new Date().toISOString().slice(0, 10)}.csv`, toCsv(CSV_COLUMNS, out));
      toast.success(`Wyeksportowano ${count(rows.length, PROBA)}.`);
    } catch (e) {
      toast.error(errorMessage(e));
    } finally {
      setExporting(false);
    }
  };

  return (
    <>
      <PageHeader
        title="Próby"
        description="Próby głosowe (logowanie i tryb testowy) oraz próby PIN. Widok administratora zawiera wyniki biometryczne."
        actions={
          <Button variant="outline" onClick={exportCsv} disabled={exporting || !q.data?.total}>
            {exporting ? <Loader2 className="animate-spin" /> : <Download />} Eksport CSV
          </Button>
        }
      />
      <Card className="mb-4">
        <CardContent className="grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-8">
          <FilterSelect id="f-kind" label="Rodzaj" value={filters.kind} onChange={set("kind")} options={[["voice", "Głos"], ["pin", "PIN"]]} />
          <FilterSelect id="f-user" label="Użytkownik" value={filters.user_id} onChange={set("user_id")} options={(users.data ?? []).map((u) => [String(u.id), `${u.name} (#${u.id})`])} />
          <FilterSelect id="f-acc" label="Wynik" value={filters.accepted} onChange={set("accepted")} options={[["true", "Przyznany"], ["false", "Odmówiony"]]} />
          <FilterSelect id="f-scen" label="Scenariusz" value={filters.scenario} onChange={set("scenario")} options={(health.data?.scenarios ?? []).map((s) => [s, SCENARIO_PL[s] ?? s])} />
          <FilterSelect id="f-src" label="Źródło" value={filters.source} onChange={set("source")} options={Object.entries(SOURCE_PL)} />
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="f-from">Od dnia</Label>
            <Input id="f-from" type="date" value={filters.from} onChange={(e) => set("from")(e.target.value)} />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="f-to">Do dnia</Label>
            <Input id="f-to" type="date" value={filters.to} onChange={(e) => set("to")(e.target.value)} />
          </div>
          <div className="flex items-end">
            <Button variant="ghost" onClick={() => { setFilters(EMPTY); setPage(0); }} className="w-full"><RotateCcw /> Wyczyść</Button>
          </div>
        </CardContent>
      </Card>
      <Card>
        <CardContent className="p-0">
          {q.isPending ? (
            <div className="flex flex-col gap-2 p-5">{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-9 w-full" />)}</div>
          ) : q.isError ? (
            <div className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></div>
          ) : q.data.items.length === 0 ? (
            <div className="p-5"><EmptyState title="Brak prób dla wybranych filtrów" /></div>
          ) : (
            <Table className={q.isPlaceholderData ? "opacity-60" : undefined}>
              <TableHeader>
                <TableRow>
                  <TableHead className={STICKY}>Czas</TableHead>
                  <TableHead>Rodzaj</TableHead>
                  <TableHead>Użytkownik</TableHead>
                  <TableHead>Źródło</TableHead>
                  <TableHead>Scenariusz</TableHead>
                  <TableHead>Wynik</TableHead>
                  <TableHead>Kontrole</TableHead>
                  <TableHead>Cyfry (oczek. / rozpozn.)</TableHead>
                  <TableHead className="text-right">Wynik mówcy</TableHead>
                  <TableHead className="text-right">Wynik CM</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.items.map((a) => (
                  <TableRow key={`${a.kind}-${a.id}`} className="group">
                    <TableCell className={`${STICKY} ${STICKY_ROW_HOVER} tabular-nums`}>{fmtTime(a.created_at)}</TableCell>
                    <TableCell>{a.kind === "voice" ? "Głos" : "PIN"}</TableCell>
                    <TableCell>{a.user_name}</TableCell>
                    <TableCell>{sourceLabel(a.kind, a.source)}</TableCell>
                    <TableCell>{a.scenario ? SCENARIO_PL[a.scenario] ?? a.scenario : "–"}</TableCell>
                    <TableCell><Badge variant={a.accepted ? TONE_BADGE.ok : TONE_BADGE.fail}>{a.accepted ? "Przyznany" : "Odmówiony"}</Badge></TableCell>
                    <TableCell>{a.kind === "voice" ? <CheckBadges checks={checksOfRow(a)} /> : "–"}</TableCell>
                    <TableCell className="font-mono text-xs">{a.expected ?? "–"} / {a.recognized ?? "–"}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNumber(a.score)}</TableCell>
                    <TableCell className="text-right tabular-nums">{fmtNumber(a.cm_score)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
      {q.data && q.data.total > 0 && (
        <div className="mt-3 flex flex-col items-center justify-between gap-2 text-sm text-muted-foreground sm:flex-row">
          <span>{count(q.data.total, PROBA)} · strona {page + 1} z {pages}</span>
          <div className="flex items-center gap-2">
            <Label htmlFor="page-size" className="font-normal">Na stronie</Label>
            <Select value={String(size)} onValueChange={(v) => { setSize(Number(v)); setPage(0); }}>
              <SelectTrigger id="page-size" className="w-20"><SelectValue /></SelectTrigger>
              <SelectContent>{PAGE_SIZES.map((n) => <SelectItem key={n} value={String(n)}>{n}</SelectItem>)}</SelectContent>
            </Select>
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p - 1)} disabled={page === 0} aria-label="Poprzednia strona"><ChevronLeft /></Button>
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages} aria-label="Następna strona"><ChevronRight /></Button>
          </div>
        </div>
      )}
    </>
  );
}

function FilterSelect({ id, label, value, onChange, options }: { id: string; label: string; value: string; onChange: (v: string) => void; options: [string, string][] }) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label htmlFor={id}>{label}</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger id={id}><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value={ALL}>Wszystkie</SelectItem>
          {options.map(([v, l]) => <SelectItem key={v} value={v}>{l}</SelectItem>)}
        </SelectContent>
      </Select>
    </div>
  );
}
