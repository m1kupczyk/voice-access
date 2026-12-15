import type { ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, ErrorBar, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ArrowDown, ArrowUp, Copy } from "lucide-react";
import { toast } from "sonner";
import { ChartFrame } from "@/components/charts";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { AXIS, GRID, LEGEND, TOOLTIP } from "@/lib/chartStyle";
import { directionTrack, EVAL_SERIES_COLOR } from "@/lib/colors";
import { cellAt, cellView, chartValue, directionMeta, distinctShortPaths, errorOffsets, intervalMarks, uiText, type UiText } from "@/lib/evalTables";
import type { Direction, EvalCell, EvalChart, EvalTable } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Arrow + hidden text label of a cell's direction; nothing for neutral cells. */
export function DirectionMark({ direction, lang, className }: { direction: Direction; lang: string; className?: string }) {
  const { arrow, label } = directionMeta(direction, lang);
  if (!arrow || !label) return null;
  const Icon = arrow === "up" ? ArrowUp : ArrowDown;
  return (
    <span className={cn("inline-flex items-center text-muted-foreground", className)} title={label}>
      <Icon className="size-3.5" aria-hidden="true" />
      <span className="sr-only">{label}</span>
    </span>
  );
}

/** Interval (CI or min–max range) as a bar on a fixed 0–100 % scale; track coloured by direction. */
export function IntervalBar({ cell, lang, className }: { cell: EvalCell; lang: string; className?: string }) {
  const m = intervalMarks(cell);
  if (!m) return null;
  const t = uiText(lang);
  const what = m.kind === "range" ? t.range : t.ci;
  const dir = directionMeta(cell.direction, lang).label;
  const label = `${what} ${cell.interval ?? ""} %, ${t.scale}${dir ? `, ${dir}` : ""}`;
  return (
    <div className={cn("relative h-2 w-full min-w-20 rounded-full", className)} style={{ background: directionTrack(cell.direction) }} role="img" aria-label={label} title={label}>
      <div
        className={cn("absolute inset-y-0 rounded-full", m.kind === "range" ? "border border-dashed border-foreground/80 bg-transparent" : "bg-foreground/65")}
        style={{ left: `${m.lo}%`, width: `max(3px, ${m.hi - m.lo}%)` }}
      />
      {m.value !== null && (
        <div className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card bg-foreground" style={{ left: `${m.value}%` }} />
      )}
    </div>
  );
}

/** A table cell: large value, k/n under it, interval bar and interval text; text cells as is. */
export function ValueCell({ cell, lang, size = "md" }: { cell: EvalCell; lang: string; size?: "md" | "lg" }) {
  const v = cellView(cell);
  const t = uiText(lang);
  if (!v.isValue) {
    return <span className={cell.kind === "count" ? "tabular-nums" : undefined}>{cell.text}</span>;
  }
  const big = size === "lg" ? "text-3xl font-semibold" : "text-base font-semibold";
  return (
    <div className={cn("flex flex-col gap-1", size === "lg" ? "min-w-0" : "min-w-28")}>
      <div className="flex items-baseline gap-1">
        <span className={cn("tabular-nums leading-none", big)}>{v.main}</span>
        {v.unit && <span className="text-xs text-muted-foreground">{v.unit}</span>}
        <DirectionMark direction={cell.direction} lang={lang} className="ml-0.5 self-center" />
      </div>
      {v.sub && <span className="text-xs tabular-nums text-muted-foreground">{v.sub}</span>}
      {v.interval && (
        <div className="flex flex-col gap-0.5">
          <IntervalBar cell={cell} lang={lang} />
          <span className="text-[11px] tabular-nums text-muted-foreground">
            {v.intervalKind === "range" ? t.range : t.ci} {v.interval}
          </span>
        </div>
      )}
    </div>
  );
}

async function copyPath(path: string, t: UiText) {
  try {
    await navigator.clipboard.writeText(path);
    toast.success(t.copied);
  } catch {
    toast.error(t.copyFailed);
  }
}

/** Short path (run directory visible), full path in the tooltip and on the copy button. */
export function SourcePath({ path, short, lang, detail }: { path: string; short?: string; lang: string; detail?: string | null }) {
  const t = uiText(lang);
  const label = short ?? distinctShortPaths([path]).get(path) ?? path;
  const title = detail ? `${path}\n${t.key}: ${detail}` : path;
  return (
    <span className="inline-flex max-w-full min-w-0 items-center gap-1">
      <span className="truncate font-mono text-xs" title={title}>{label}</span>
      <Button type="button" variant="ghost" size="icon" className="size-6 shrink-0 [&_svg]:size-3.5" onClick={() => copyPath(path, t)} aria-label={`${t.copy}: ${path}`} title={t.copy}>
        <Copy />
      </Button>
    </span>
  );
}

/** Collapsed "Sources (N)" list with distinguishable short paths. */
export function SourcesList({ sources, lang }: { sources: string[]; lang: string }) {
  const t = uiText(lang);
  const uniq = [...new Set(sources)];
  const short = distinctShortPaths(uniq);
  return (
    <details className="group rounded-md border bg-muted/30 px-3 py-2 text-xs">
      <summary className="cursor-pointer select-none font-medium text-muted-foreground">{t.sources} ({uniq.length})</summary>
      <ul className="mt-2 flex flex-col gap-0.5">
        {uniq.map((s) => <li key={s} className="min-w-0"><SourcePath path={s} short={short.get(s)} lang={lang} /></li>)}
      </ul>
    </details>
  );
}

/** Wraps a long category label over lines of at most `max` characters (SVG tick). */
function WrappedTick({ x, y, payload, max = 18 }: { x?: number; y?: number; payload?: { value: string }; max?: number }) {
  const words = String(payload?.value ?? "").split(" ");
  const lines: string[] = [];
  for (const w of words) {
    const last = lines[lines.length - 1];
    if (last !== undefined && `${last} ${w}`.length <= max) lines[lines.length - 1] = `${last} ${w}`;
    else lines.push(w);
  }
  return (
    <text x={x} y={y} textAnchor="end" fill="var(--color-muted-foreground)" fontSize={11}>
      {lines.map((l, i) => <tspan key={i} x={(x ?? 0) - 4} dy={i === 0 ? `${-(lines.length - 1) * 0.55 + 0.35}em` : "1.1em"}>{l}</tspan>)}
    </text>
  );
}

interface TooltipEntry { dataKey?: unknown; name?: unknown; color?: string; payload?: Record<string, unknown> }

function EvalTooltip({ active, payload, label, lang }: { active?: boolean; payload?: TooltipEntry[]; label?: ReactNode; lang: string }) {
  if (!active || !payload?.length) return null;
  const t = uiText(lang);
  return (
    <div className="rounded-lg border bg-popover px-3 py-2 text-xs text-popover-foreground shadow-md">
      <p className="mb-1 font-semibold">{label}</p>
      {payload.map((p) => {
        const cell = p.payload?.[`${String(p.dataKey)}__cell`] as EvalCell | undefined;
        if (!cell) return null;
        return (
          <p key={String(p.dataKey)} className="flex items-center gap-1.5 tabular-nums">
            <span className="inline-block size-2.5 rounded-sm" style={{ background: p.color }} aria-hidden="true" />
            <span>{String(p.name)}:</span>
            <span className="font-semibold">{cell.main} {cell.unit}</span>
            {cell.sub && <span className="text-muted-foreground">({cell.sub})</span>}
            {cell.interval && <span className="text-muted-foreground">{cell.interval_kind === "range" ? t.range : t.ci} {cell.interval}</span>}
          </p>
        );
      })}
    </div>
  );
}

/**
 * Horizontal grouped bars from a stored chart spec: bar = stored value, whisker = stored interval
 * (CI), 0–100 % axis. Series colours in the stored series order; table view with the cell texts.
 */
export function EvalChartView({ table, chart, lang }: { table: EvalTable; chart: EvalChart; lang: string }) {
  const t = uiText(lang);
  const rows = chart.categories.map((cat) => {
    const row: Record<string, unknown> = { label: cat.label };
    for (const s of chart.series) {
      const ref = cat.cells[s.id];
      const cell = ref ? cellAt(table, ref) : null;
      if (!cell) continue;
      row[s.id] = chartValue(cell);
      row[`${s.id}__err`] = errorOffsets(cell);
      row[`${s.id}__cell`] = cell;
    }
    return row;
  });
  const series = chart.series.slice(0, EVAL_SERIES_COLOR.length);
  const height = Math.max(150, chart.categories.length * (series.length * 16 + 24) + (series.length > 1 ? 72 : 44));
  return (
    <ChartFrame
      title={<p className="text-sm font-medium">{chart.title}</p>}
      label={chart.title}
      heightPx={height}
      toggleLabels={{ chart: t.chart, table: t.table }}
      chart={
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 0 }} barGap={2} barCategoryGap={10}>
            <CartesianGrid {...GRID} horizontal={false} vertical />
            <XAxis type="number" domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} unit=" %" {...AXIS} />
            <YAxis type="category" dataKey="label" width={140} interval={0} tick={<WrappedTick />} {...AXIS} />
            <Tooltip {...TOOLTIP} content={<EvalTooltip lang={lang} />} />
            {series.length > 1 && <Legend {...LEGEND} />}
            {series.map((s, i) => (
              <Bar key={s.id} dataKey={s.id} name={s.label} fill={EVAL_SERIES_COLOR[i]} radius={[0, 4, 4, 0]} maxBarSize={14} minPointSize={2} isAnimationActive={false}>
                <ErrorBar dataKey={`${s.id}__err`} direction="x" width={6} stroke="var(--color-foreground)" strokeWidth={1.25} isAnimationActive={false} />
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      }
      table={
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead className="normal-case" />
              {series.map((s) => <TableHead key={s.id} className="normal-case">{s.label}</TableHead>)}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((r) => (
              <TableRow key={String(r.label)}>
                <TableCell>{String(r.label)}</TableCell>
                {series.map((s) => {
                  const cell = r[`${s.id}__cell`] as EvalCell | undefined;
                  return <TableCell key={s.id} className="tabular-nums">{cell?.text ?? "—"}</TableCell>;
                })}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      }
    />
  );
}
