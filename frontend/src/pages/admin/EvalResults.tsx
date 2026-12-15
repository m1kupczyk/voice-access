import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, Info } from "lucide-react";
import { PathText } from "@/components/PathText";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, ApiError } from "@/lib/api";
import type { EvalTable } from "@/lib/types";

const LANG_PL: Record<string, string> = { pl: "Polski", en: "English" };
const LABELS: Record<string, { source: string; ci: string; note: string }> = {
  pl: { source: "Źródło", ci: "PU", note: "Uwaga" },
  en: { source: "Source", ci: "CI", note: "Note" },
};

/**
 * Read-only view of the stored thesis tables (api.eval_tables_json): every cell is shown exactly
 * as written by src.eval.thesis_tables; nothing is computed here.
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
  const tables = c.tables[current] ?? [];
  const labels = LABELS[current] ?? LABELS.en!;

  return (
    <>
      <PageHeader
        title="Wyniki ewaluacji"
        description="Tabele wyników wygenerowane z zapisanych wyników offline (results/). Tylko do odczytu: panel niczego nie przelicza."
        actions={langs.length > 1 && (
          <div role="group" aria-label="Język tabel" className="inline-flex rounded-md border p-0.5">
            {langs.map((l) => (
              <Button key={l} size="sm" variant={l === current ? "secondary" : "ghost"} className="h-7" aria-pressed={l === current} onClick={() => setLang(l)}>
                {LANG_PL[l] ?? l}
              </Button>
            ))}
          </div>
        )}
      />
      <div className="mb-6 flex flex-col gap-2 rounded-md border bg-muted/40 p-3 text-sm text-muted-foreground">
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <Info className="size-4 shrink-0" aria-hidden="true" />
          Plik: <PathText path={q.data.path} />
          {c.git_commit && <span>· commit <code className="font-mono text-xs">{c.git_commit.slice(0, 10)}</code></span>}
        </p>
        {c.git_dirty && (
          <p className="flex items-center gap-2 text-amber-700 dark:text-warning">
            <AlertTriangle className="size-4 shrink-0" aria-hidden="true" /> Tabele wygenerowano z niezacommitowanymi zmianami (git_dirty).
          </p>
        )}
      </div>
      {tables.length === 0 ? <EmptyState title="Plik nie zawiera tabel" /> : (
        <div className="flex flex-col gap-6">
          {tables.map((t) => <EvalTableCard key={t.key} t={t} labels={labels} />)}
        </div>
      )}
    </>
  );
}

function EvalTableCard({ t, labels }: { t: EvalTable; labels: { source: string; ci: string; note: string } }) {
  const right = (i: number) => t.align[i] === "r";
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base leading-snug [overflow-wrap:anywhere]">{t.key}. {t.caption}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <Table>
          <TableHeader>
            <TableRow>
              {t.header.map((h, i) => <TableHead key={i} className={right(i) ? "text-right normal-case" : "normal-case"}>{h}</TableHead>)}
            </TableRow>
          </TableHeader>
          <TableBody>
            {t.rows.map((r, ri) => (
              <TableRow key={ri}>
                {r.map((cell, i) => <TableCell key={i} className={right(i) ? "text-right tabular-nums" : undefined}>{cell}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
        <div className="flex flex-col gap-1 text-xs text-muted-foreground [overflow-wrap:anywhere]">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>{labels.source}:</span>
            {[...new Set(t.sources)].map((s) => <PathText key={s} path={s} />)}
          </div>
          <p>{labels.ci}: {t.ci_method}</p>
          {t.notes.map((n, i) => <p key={i}>{labels.note}: {n}</p>)}
        </div>
      </CardContent>
    </Card>
  );
}
