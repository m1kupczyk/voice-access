import { useMemo, useState, type ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Table as TableIcon } from "lucide-react";
import { EmptyState } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { fmtDay, fmtNumber, SCENARIO_PL } from "@/lib/format";
import type { DailyCount, Histogram } from "@/lib/types";

/** Categorical slots in fixed order (CSS variables, light/dark stepped in index.css). */
const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)", "var(--series-5)"];

const AXIS = { stroke: "var(--color-muted-foreground)", fontSize: 12, tickLine: false, axisLine: false } as const;
const GRID = { stroke: "var(--color-border)", strokeDasharray: "3 3", vertical: false } as const;
const TOOLTIP = {
  contentStyle: { background: "var(--color-popover)", border: "1px solid var(--color-border)", borderRadius: 8, color: "var(--color-popover-foreground)", fontSize: 12 },
  labelStyle: { color: "var(--color-popover-foreground)", fontWeight: 600 },
  itemStyle: { color: "var(--color-popover-foreground)" },
  cursor: { fill: "var(--color-muted)", opacity: 0.6 },
  itemSorter: () => 0, // keep series order (stable sort), not alphabetical
} as const;
const LEGEND = { wrapperStyle: { fontSize: 12, color: "var(--color-muted-foreground)" }, iconType: "square" as const, iconSize: 10, itemSorter: null };

/** Chart with a "table view" toggle (identity and values never by colour alone). */
function ChartFrame({ chart, table, label }: { chart: ReactNode; table: ReactNode; label: string }) {
  const [showTable, setShowTable] = useState(false);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-end">
        <Button variant="ghost" size="sm" onClick={() => setShowTable((v) => !v)} aria-pressed={showTable}>
          <TableIcon /> {showTable ? "Wykres" : "Tabela"}
        </Button>
      </div>
      {showTable ? <div className="max-h-72 overflow-auto">{table}</div> : <div className="h-72" role="img" aria-label={label}>{chart}</div>}
    </div>
  );
}

const DAILY_SERIES: { key: keyof Omit<DailyCount, "date">; label: string }[] = [
  { key: "voice_accepted", label: "Głos: przyznany" },
  { key: "voice_rejected", label: "Głos: odmówiony" },
  { key: "pin_accepted", label: "PIN: przyznany" },
  { key: "pin_rejected", label: "PIN: odmówiony" },
];

export function DailyChart({ data }: { data: DailyCount[] }) {
  const rows = data.map((d) => ({ ...d, day: fmtDay(d.date) }));
  const total = data.reduce((s, d) => s + d.voice_accepted + d.voice_rejected + d.pin_accepted + d.pin_rejected, 0);
  if (total === 0) return <EmptyState title="Brak prób w wybranym okresie" />;
  return (
    <ChartFrame
      label="Liczba prób dziennie według metody i wyniku"
      chart={
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
            <CartesianGrid {...GRID} />
            <XAxis dataKey="day" {...AXIS} />
            <YAxis allowDecimals={false} {...AXIS} />
            <Tooltip {...TOOLTIP} />
            <Legend {...LEGEND} />
            {DAILY_SERIES.map((s, i) => (
              <Bar key={s.key} dataKey={s.key} name={s.label} stackId="a" fill={SERIES[i]} stroke="var(--color-card)" strokeWidth={1} maxBarSize={36} />
            ))}
          </BarChart>
        </ResponsiveContainer>
      }
      table={
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Dzień</TableHead>
              {DAILY_SERIES.map((s) => <TableHead key={s.key} className="text-right">{s.label}</TableHead>)}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={r.date}>
                <TableCell>{r.day}</TableCell>
                {DAILY_SERIES.map((s) => <TableCell key={s.key} className="text-right tabular-nums">{r[s.key]}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      }
    />
  );
}

/**
 * Stacked score histogram per scenario label with the decision threshold.
 * Colours follow the scenario's position in api.scenarios (never its rank in the data).
 */
export function ScoreHistogram({ hist, threshold, scenarios, label }: { hist: Histogram; threshold: number | null; scenarios: string[]; label: string }) {
  const order = useMemo(() => {
    const known = scenarios.filter((s) => s in hist.counts);
    const extra = Object.keys(hist.counts).filter((s) => !scenarios.includes(s));
    return [...known, ...extra];
  }, [hist, scenarios]);
  const colorOf = (s: string) => {
    const i = scenarios.indexOf(s);
    return SERIES[i >= 0 ? i : Math.min(scenarios.length, SERIES.length - 1)] ?? SERIES[SERIES.length - 1];
  };
  if (hist.edges.length < 2) return <EmptyState title="Brak ocenionych prób" />;
  const width = (hist.edges[1] ?? 0) - (hist.edges[0] ?? 0);
  const rows = hist.edges.slice(0, -1).map((lo, i) => {
    const row: Record<string, number | string> = { center: lo + width / 2, range: `${fmtNumber(lo, 2)} – ${fmtNumber(hist.edges[i + 1] ?? lo, 2)}` };
    for (const s of order) row[s] = hist.counts[s]?.[i] ?? 0;
    return row;
  });
  const lo = hist.edges[0] ?? 0;
  const hi = hist.edges[hist.edges.length - 1] ?? 1;
  const domain: [number, number] = [Math.min(lo, threshold ?? lo), Math.max(hi, threshold ?? hi)];
  return (
    <ChartFrame
      label={label}
      chart={
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 20, right: 12, left: -16, bottom: 0 }} barCategoryGap={1}>
            <CartesianGrid {...GRID} />
            <XAxis dataKey="center" type="number" domain={domain} tickFormatter={(v: number) => fmtNumber(v, 2)} {...AXIS} />
            <YAxis allowDecimals={false} {...AXIS} />
            <Tooltip {...TOOLTIP} labelFormatter={(_, p) => String(p?.[0]?.payload?.range ?? "")} formatter={(v, n) => [v, SCENARIO_PL[String(n)] ?? n]} />
            <Legend {...LEGEND} formatter={(v: string) => SCENARIO_PL[v] ?? v} />
            {order.map((s) => (
              <Bar key={s} dataKey={s} name={s} stackId="h" fill={colorOf(s)} stroke="var(--color-card)" strokeWidth={1} />
            ))}
            {threshold !== null && (
              <ReferenceLine x={threshold} stroke="var(--color-foreground)" strokeDasharray="5 4" strokeWidth={1.5} label={{ value: `próg ${fmtNumber(threshold)}`, position: "top", fill: "var(--color-foreground)", fontSize: 12 }} />
            )}
          </BarChart>
        </ResponsiveContainer>
      }
      table={
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Przedział</TableHead>
              {order.map((s) => <TableHead key={s} className="text-right">{SCENARIO_PL[s] ?? s}</TableHead>)}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={String(r.range)}>
                <TableCell className="tabular-nums">{r.range}</TableCell>
                {order.map((s) => <TableCell key={s} className="text-right tabular-nums">{r[s]}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      }
    />
  );
}
