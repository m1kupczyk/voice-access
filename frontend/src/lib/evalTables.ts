// Helpers for the "Wyniki ewaluacji" page (tables.json schema 2). Nothing here computes a shown
// number or parses cell text: values are shown as formatted by src.eval.thesis_tables; raw
// values only place marks (interval bars, chart bars).
import type { Direction, EvalCell, EvalCellRef, EvalColumn, EvalTable } from "@/lib/types";

export type Lang = "pl" | "en";

export const UI = {
  pl: {
    highlights: "Najważniejsze wyniki",
    questions: "Pytania",
    howToRead: "Jak czytać",
    cellHelp: "W komórce: duża liczba to odsetek, pod nią k/n (ile prób z ilu), pasek to przedział ufności (PU) na skali 0–100 %. Tło paska od strony „gorzej” (czerwone) do „lepiej” (zielone); strzałka mówi to samo: ↑ wyżej = lepiej, ↓ niżej = lepiej. Bez strzałki i koloru: miara bez kierunku.",
    rangeHelp: "Pasek przerywany: zakres min–max w rotacji, nie PU.",
    sources: "Źródła",
    showControls: "Pokaż kontrole",
    hideControls: "Ukryj kontrole",
    controlsHidden: "Widoczne wiersze główne (wariant wdrożony i cytowany).",
    glossary: "Słowniczek",
    glossaryDesc: "Definicje miar używanych w tabelach.",
    goTable: "Tabela",
    ci: "PU",
    range: "zakres",
    higher: "wyżej = lepiej",
    lower: "niżej = lepiej",
    chart: "Wykres",
    table: "Tabela",
    copy: "Kopiuj pełną ścieżkę",
    copied: "Skopiowano ścieżkę.",
    copyFailed: "Nie udało się skopiować ścieżki.",
    note: "Uwaga",
    ciMethod: "PU",
    source: "Źródło",
    key: "klucz",
    scale: "skala 0–100 %",
    noTables: "Plik nie zawiera tabel",
    oldSchema: "Plik w starym formacie (bez surowych wartości): komórki pokazane jako tekst.",
    chartOf: "Wykres",
  },
  en: {
    highlights: "Key results",
    questions: "Questions",
    howToRead: "How to read",
    cellHelp: "In a cell: the large number is the rate, below it k/n (attempts out of total), the bar is the confidence interval (CI) on a 0–100 % scale. The bar background runs from the \"worse\" end (red) to the \"better\" end (green); the arrow says the same: ↑ higher is better, ↓ lower is better. No arrow and no colour: a measure without direction.",
    rangeHelp: "Dashed bar: min–max range over the rotation, not a CI.",
    sources: "Sources",
    showControls: "Show controls",
    hideControls: "Hide controls",
    controlsHidden: "Main rows shown (deployed and quoted variant).",
    glossary: "Glossary",
    glossaryDesc: "Definitions of the measures used in the tables.",
    goTable: "Table",
    ci: "CI",
    range: "range",
    higher: "higher is better",
    lower: "lower is better",
    chart: "Chart",
    table: "Table",
    copy: "Copy full path",
    copied: "Path copied.",
    copyFailed: "Could not copy the path.",
    note: "Note",
    ciMethod: "CI",
    source: "Source",
    key: "key",
    scale: "scale 0–100 %",
    noTables: "The file contains no tables",
    oldSchema: "Old file format (no raw values): cells shown as text.",
    chartOf: "Chart",
  },
} as const;

export type UiText = { [K in keyof typeof UI.pl]: string };

export function uiText(lang: string): UiText {
  return lang === "en" ? UI.en : UI.pl;
}

/** Direction -> arrow and its text label (colour is never the only carrier). */
export function directionMeta(d: Direction, lang: string): { arrow: "up" | "down" | null; label: string | null } {
  const t = uiText(lang);
  if (d === "higher_better") return { arrow: "up", label: t.higher };
  if (d === "lower_better") return { arrow: "down", label: t.lower };
  return { arrow: null, label: null };
}

/** What a value cell shows, as stored: big value, unit, k/n line and interval text. */
export interface CellView {
  main: string;
  unit: string;
  sub: string | null;
  interval: string | null;
  intervalKind: "ci" | "range" | null;
  isValue: boolean;
}

export function cellView(cell: EvalCell): CellView {
  const isValue = cell.kind === "rate" || cell.kind === "number" || cell.kind === "kn";
  return {
    main: cell.main || cell.text,
    unit: cell.unit,
    sub: cell.sub,
    interval: cell.interval,
    intervalKind: cell.interval_kind,
    isValue,
  };
}

/** Positions (percent of a 0–100 % scale) of a cell's interval and value; null if not a % cell. */
export interface IntervalMarks { lo: number; hi: number; value: number | null; kind: "ci" | "range" }

const num = (x: unknown): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
const clamp = (x: number) => Math.min(100, Math.max(0, x));

export function intervalMarks(cell: EvalCell): IntervalMarks | null {
  const raw = cell.raw;
  if (!raw || raw.unit !== "%" || !cell.interval_kind) return null;
  const lo = num(cell.interval_kind === "range" ? raw.min : raw.ci_lo);
  const hi = num(cell.interval_kind === "range" ? raw.max : raw.ci_hi);
  if (lo === null || hi === null) return null;
  const v = num(raw.rate) ?? num(raw.value);
  return { lo: clamp(lo), hi: clamp(hi), value: v === null ? null : clamp(v), kind: cell.interval_kind };
}

/** Value of a % cell for a chart bar (stored raw value, unchanged). */
export function chartValue(cell: EvalCell): number | null {
  if (!cell.raw || cell.raw.unit !== "%") return null;
  return num(cell.raw.rate) ?? num(cell.raw.value);
}

/** Error-bar offsets below/above the bar (plot geometry for Recharts' ErrorBar, never shown). */
export function errorOffsets(cell: EvalCell): [number, number] | null {
  const m = intervalMarks(cell);
  const v = chartValue(cell);
  if (!m || v === null) return null;
  return [Math.max(0, v - m.lo), Math.max(0, m.hi - v)];
}

/** Cell at (row id, column id), or null. */
export function cellAt(t: EvalTable, ref: EvalCellRef): EvalCell | null {
  const r = t.row_meta?.findIndex((m) => m.id === ref.row) ?? -1;
  const c = t.columns?.findIndex((col) => col.id === ref.col) ?? -1;
  if (r < 0 || c < 0) return null;
  return t.cells?.[r]?.[c] ?? null;
}

/** Columns shown as their own column (a column merged into another cell is skipped). */
export function visibleColumns(t: EvalTable): { col: EvalColumn; index: number }[] {
  return (t.columns ?? []).map((col, index) => ({ col, index })).filter(({ col }) => !col.merged_into);
}

/** Count of rows in group "control" (T4). */
export function controlCount(t: EvalTable): number {
  return (t.row_meta ?? []).filter((m) => m.group === "control").length;
}

/** Row indices to show: control rows only when asked. */
export function visibleRows(t: EvalTable, showControls: boolean): number[] {
  const meta = t.row_meta ?? [];
  return t.rows.map((_, i) => i).filter((i) => showControls || meta[i]?.group !== "control");
}

/** Schema 2 table: structured cells present and matching the rows. */
export function hasCells(t: EvalTable): boolean {
  return !!t.cells && !!t.columns && !!t.row_meta && t.cells.length === t.rows.length;
}

/**
 * Short, mutually distinguishable labels for paths: as few trailing segments as keep them
 * unique, at least the run directory and the file ("…/own_spk01_seed1234/metrics.json").
 */
export function distinctShortPaths(paths: string[]): Map<string, string> {
  const uniq = [...new Set(paths)];
  const parts = new Map(uniq.map((p) => [p, p.split("/")]));
  const out = new Map<string, string>();
  for (const p of uniq) {
    const segs = parts.get(p) ?? [p];
    let n = Math.min(2, segs.length);
    const label = (k: number, s: string[]) => (k >= s.length ? s.join("/") : `…/${s.slice(-k).join("/")}`);
    while (n < segs.length && uniq.some((q) => q !== p && label(n, parts.get(q) ?? []) === label(n, segs))) n++;
    out.set(p, label(n, segs));
  }
  return out;
}

/** DOM id of a table card (highlight links). */
export function tableAnchor(key: string): string {
  return `table-${key}`;
}
