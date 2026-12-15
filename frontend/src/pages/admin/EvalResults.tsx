import { useState, type MouseEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, BookOpen, Info } from "lucide-react";
import { DirectionMark, EvalChartView, SourcePath, SourcesList, ValueCell } from "@/components/EvalViews";
import { PathText } from "@/components/PathText";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, ApiError } from "@/lib/api";
import { controlCount, hasCells, tableAnchor, uiText, visibleColumns, visibleRows, type UiText } from "@/lib/evalTables";
import type { EvalGlossaryItem, EvalHighlight, EvalSection, EvalTable } from "@/lib/types";
import { cn } from "@/lib/utils";

const LANG_NAME: Record<string, string> = { pl: "Polski", en: "English" };

function scrollToId(e: MouseEvent<HTMLAnchorElement>, id: string) {
  const el = document.getElementById(id);
  if (!el) return;
  e.preventDefault();
  el.scrollIntoView({ behavior: "smooth", block: "start" });
}

/**
 * Read-only view of the stored thesis tables (api.eval_tables_json). Every value, label,
 * direction, group, chart and highlight comes from tables.json as written by
 * src.eval.thesis_tables; the page computes no number and never parses cell text.
 */
export function EvalResultsPage() {
  const q = useQuery({ queryKey: ["eval-tables"], queryFn: api.evalTables, staleTime: Infinity });
  const [lang, setLang] = useState<string | null>(null);

  if (q.isError) {
    if (q.error instanceof ApiError && q.error.status === 404) {
      return (
        <>
          <PageHeader title="Wyniki ewaluacji" />
          <EmptyState title="Brak pliku z tabelami">
            Serwer nie znalazł <code className="font-mono">{q.error.detail.replace(/^eval tables not found: /, "")}</code> (klucz <code className="font-mono">api.eval_tables_json</code>).
          </EmptyState>
        </>
      );
    }
    return <ErrorState error={q.error} onRetry={() => q.refetch()} />;
  }
  if (!q.data) {
    return (
      <>
        <PageHeader title="Wyniki ewaluacji" />
        <div className="flex flex-col gap-4">{Array.from({ length: 3 }, (_, i) => <Skeleton key={i} className="h-48 w-full" />)}</div>
      </>
    );
  }

  const c = q.data.content;
  const langs = Object.keys(c.tables);
  const current = lang && c.tables[lang] ? lang : c.default_language in c.tables ? c.default_language : langs[0] ?? "";
  const t = uiText(current);
  const tables = c.tables[current] ?? [];
  const sections = c.sections?.[current] ?? [];
  const glossary = c.glossary?.[current] ?? [];
  const highlights = c.highlights?.[current] ?? [];
  const byKey = new Map(tables.map((tb) => [tb.key, tb]));
  const structured = sections.length > 0 && tables.every(hasCells);

  return (
    <>
      <PageHeader
        title="Wyniki ewaluacji"
        description="Wyniki offline i testów na żywo, wygenerowane z zapisanych plików results/. Tylko do odczytu: panel niczego nie przelicza."
        actions={
          <>
            {glossary.length > 0 && <GlossarySheet items={glossary} t={t} />}
            {langs.length > 1 && (
              <div role="group" aria-label="Język tabel" className="inline-flex rounded-md border p-0.5">
                {langs.map((l) => (
                  <Button key={l} size="sm" variant={l === current ? "secondary" : "ghost"} className="h-7" aria-pressed={l === current} onClick={() => setLang(l)}>
                    {LANG_NAME[l] ?? l}
                  </Button>
                ))}
              </div>
            )}
          </>
        }
      />
      <div className="mb-6 flex flex-col gap-2 rounded-md border bg-muted/40 p-3 text-sm text-muted-foreground">
        <p className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
          <Info className="size-4 shrink-0" aria-hidden="true" />
          Plik: <PathText path={q.data.path} />
          {c.git_commit && <span>· commit <code className="font-mono text-xs">{c.git_commit.slice(0, 10)}</code></span>}
        </p>
        {c.git_dirty && (
          <p className="flex items-center gap-2 text-amber-700 dark:text-warning">
            <AlertTriangle className="size-4 shrink-0" aria-hidden="true" /> Tabele wygenerowano z niezacommitowanymi zmianami (git_dirty).
          </p>
        )}
        {!structured && tables.length > 0 && <p>{t.oldSchema}</p>}
      </div>

      {tables.length === 0 ? <EmptyState title={t.noTables} /> : structured ? (
        <div className="flex flex-col gap-10">
          {highlights.length > 0 && <Highlights items={highlights} glossary={glossary} lang={current} t={t} />}
          <nav aria-label={t.questions} className="flex flex-col gap-2">
            <p className="text-sm text-muted-foreground">{t.cellHelp}</p>
            <ul className="flex flex-wrap gap-2">
              {sections.map((s) => (
                <li key={s.id}>
                  <a href={`#section-${s.id}`} onClick={(e) => scrollToId(e, `section-${s.id}`)} className="inline-flex rounded-full border bg-card px-3 py-1 text-sm hover:bg-muted focus-visible:ring-[3px] focus-visible:ring-ring/50 focus-visible:outline-none">
                    {s.title}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
          {sections.map((s) => (
            <SectionBlock key={s.id} section={s} tables={s.tables.map((k) => byKey.get(k)).filter((x): x is EvalTable => !!x)} lang={current} t={t} />
          ))}
        </div>
      ) : (
        <div className="flex flex-col gap-6">{tables.map((tb) => <PlainTableCard key={tb.key} table={tb} lang={current} t={t} />)}</div>
      )}
    </>
  );
}

function GlossarySheet({ items, t }: { items: EvalGlossaryItem[]; t: UiText }) {
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button variant="outline" size="sm" className="h-8"><BookOpen /> {t.glossary}</Button>
      </DialogTrigger>
      <DialogContent className="top-0 right-0 left-auto h-dvh w-full max-w-md translate-x-0 translate-y-0 content-start overflow-y-auto rounded-none border-y-0 border-r-0 sm:max-w-md">
        <DialogHeader>
          <DialogTitle>{t.glossary}</DialogTitle>
          <DialogDescription>{t.glossaryDesc}</DialogDescription>
        </DialogHeader>
        <dl className="flex flex-col gap-4 text-sm">
          {items.map((g) => (
            <div key={g.id}>
              <dt className="font-semibold">{g.term}</dt>
              <dd className="text-muted-foreground">{g.definition}</dd>
            </div>
          ))}
        </dl>
      </DialogContent>
    </Dialog>
  );
}

function Highlights({ items, glossary, lang, t }: { items: EvalHighlight[]; glossary: EvalGlossaryItem[]; lang: string; t: UiText }) {
  const defs = new Map(glossary.map((g) => [g.id, g]));
  return (
    <section aria-labelledby="eval-highlights" className="flex flex-col gap-3">
      <h2 id="eval-highlights" className="text-lg font-semibold">{t.highlights}</h2>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {items.map((h) => {
          const def = h.measure ? defs.get(h.measure) : undefined;
          return (
            <Card key={h.id} className="flex min-w-0 flex-col">
              <CardHeader className="pb-2">
                <p className="text-sm font-medium leading-snug">{h.label}</p>
              </CardHeader>
              <CardContent className="flex flex-1 flex-col gap-3">
                <ValueCell cell={h.cell} lang={lang} size="lg" />
                {def && <p className="text-xs text-muted-foreground"><span className="font-medium text-foreground">{def.term}:</span> {def.definition}</p>}
                <div className="mt-auto flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 border-t pt-2">
                  <a href={`#${tableAnchor(h.table)}`} onClick={(e) => scrollToId(e, tableAnchor(h.table))} className="text-xs font-medium text-primary hover:underline">
                    {t.goTable} {h.table} →
                  </a>
                  {h.source && <SourcePath path={h.source} lang={lang} detail={h.key} />}
                </div>
              </CardContent>
            </Card>
          );
        })}
      </div>
    </section>
  );
}

function SectionBlock({ section, tables, lang, t }: { section: EvalSection; tables: EvalTable[]; lang: string; t: UiText }) {
  const hid = `section-${section.id}-title`;
  return (
    <section id={`section-${section.id}`} aria-labelledby={hid} className="flex scroll-mt-20 flex-col gap-4">
      <div className="flex flex-col gap-1">
        <h2 id={hid} className="text-xl font-semibold tracking-tight">{section.title}</h2>
        <p className="text-sm text-muted-foreground">{section.intro}</p>
      </div>
      <details open className="rounded-md border bg-muted/30 px-3 py-2 text-sm">
        <summary className="cursor-pointer select-none font-medium">{t.howToRead}</summary>
        <ul className="mt-2 flex list-disc flex-col gap-1 pl-5 text-muted-foreground">
          {section.how_to_read.map((line, i) => <li key={i}>{line}</li>)}
        </ul>
      </details>
      {tables.map((tb) => <TableCard key={tb.key} table={tb} lang={lang} t={t} />)}
    </section>
  );
}

function TableCard({ table, lang, t }: { table: EvalTable; lang: string; t: UiText }) {
  const [showControls, setShowControls] = useState(false);
  const nControls = controlCount(table);
  const cols = visibleColumns(table);
  const rows = visibleRows(table, showControls);
  const charts = table.charts ?? [];
  const hasRange = (table.cells ?? []).some((r) => r.some((c) => c.interval_kind === "range"));
  return (
    <Card id={tableAnchor(table.key)} className="min-w-0 scroll-mt-20">
      <CardHeader>
        <CardTitle className="flex items-start gap-2">
          <Badge variant="outline" className="mt-0.5 shrink-0 font-mono">{table.key}</Badge>
          <span className="text-sm font-normal leading-snug text-muted-foreground [overflow-wrap:anywhere]">{table.caption}</span>
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {charts.length > 0 && (
          <div className={cn("grid gap-6", charts.length > 1 && "lg:grid-cols-2")}>
            {charts.map((ch) => <EvalChartView key={ch.id} table={table} chart={ch} lang={lang} />)}
          </div>
        )}
        {nControls > 0 && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
            <Button variant="outline" size="sm" aria-expanded={showControls} onClick={() => setShowControls((v) => !v)}>
              {showControls ? t.hideControls : `${t.showControls} (${nControls})`}
            </Button>
            {!showControls && <span className="text-muted-foreground">{t.controlsHidden}</span>}
          </div>
        )}
        <Table>
          <TableHeader>
            <TableRow>
              {cols.map(({ col }, i) => (
                <TableHead key={col.id} className={cn("normal-case", i === 0 && "sticky left-0 z-10 bg-card")}>
                  <span className="inline-flex items-center gap-1">
                    {col.label}
                    {col.direction && <DirectionMark direction={col.direction} lang={lang} />}
                  </span>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((ri) => {
              const group = table.row_meta?.[ri]?.group;
              return (
                <TableRow key={table.row_meta?.[ri]?.id ?? ri} data-group={group ?? undefined}>
                  {cols.map(({ col, index }, i) => {
                    const cell = table.cells?.[ri]?.[index];
                    if (!cell) return <TableCell key={col.id} />;
                    const text = cell.kind === "text";
                    return (
                      <TableCell
                        key={col.id}
                        className={cn("align-top", text && "min-w-28 max-w-56 whitespace-normal", i === 0 && "sticky left-0 z-10 bg-card font-medium")}
                      >
                        <ValueCell cell={cell} lang={lang} />
                      </TableCell>
                    );
                  })}
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
        <TableFooter table={table} lang={lang} t={t} extra={hasRange ? t.rangeHelp : null} />
      </CardContent>
    </Card>
  );
}

function TableFooter({ table, lang, t, extra }: { table: EvalTable; lang: string; t: UiText; extra?: string | null }) {
  return (
    <div className="flex flex-col gap-2 text-xs text-muted-foreground [overflow-wrap:anywhere]">
      <p>{t.ciMethod}: {table.ci_method}</p>
      {table.notes.map((n, i) => <p key={i}>{t.note}: {n}</p>)}
      {extra && <p>{extra}</p>}
      <SourcesList sources={table.sources} lang={lang} />
    </div>
  );
}

/** Old tables.json (schema 1, no structured cells): cells as stored text. */
function PlainTableCard({ table, lang, t }: { table: EvalTable; lang: string; t: UiText }) {
  return (
    <Card id={tableAnchor(table.key)}>
      <CardHeader>
        <CardTitle className="text-base leading-snug [overflow-wrap:anywhere]">{table.key}. {table.caption}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <Table>
          <TableHeader>
            <TableRow>{table.header.map((h, i) => <TableHead key={i} className="normal-case">{h}</TableHead>)}</TableRow>
          </TableHeader>
          <TableBody>
            {table.rows.map((r, ri) => <TableRow key={ri}>{r.map((cell, i) => <TableCell key={i} className="tabular-nums">{cell}</TableCell>)}</TableRow>)}
          </TableBody>
        </Table>
        <TableFooter table={table} lang={lang} t={t} />
      </CardContent>
    </Card>
  );
}
