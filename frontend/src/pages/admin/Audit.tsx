import { useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { keyValues } from "@/lib/audit";
import { PAGE_SIZES } from "@/lib/constants";
import { fmtTime } from "@/lib/format";
import { count, WPIS } from "@/lib/plural";

const ACTION_PL: Record<string, string> = {
  create_admin: "Utworzenie administratora",
  admin_login: "Logowanie administratora",
  admin_login_failed: "Nieudane logowanie administratora",
  admin_logout: "Wylogowanie administratora",
  create_user: "Rejestracja użytkownika",
  enroll: "Nagranie wzorcowe (legacy)",
  add_sample: "Dodanie próbki głosu",
  reenroll: "Ponowna rejestracja głosu",
  enroll_request_create: "Wniosek użytkownika (próbka / rejestracja)",
  enroll_request_approve: "Zatwierdzenie wniosku",
  enroll_request_reject: "Odrzucenie wniosku",
  enroll_request_expire: "Wygaśnięcie wniosku",
  unlock_user: "Odblokowanie konta",
  reset_pin: "Reset PIN-u",
  delete_user: "Usunięcie użytkownika",
  settings_change: "Zmiana ustawienia",
  export_attempts_csv: "Eksport CSV (/stats.csv)",
  file_download: "Pobranie pliku (użytkownik)",
  file_denied: "Odmowa pobrania pliku (użytkownik)",
};
const ALL = "all";

/** Old/new value as "key: value" lines (nested keys dotted); a bare value without a key. */
function KeyValues({ value }: { value: unknown }) {
  const pairs = keyValues(value);
  if (!pairs.length) return <span className="text-muted-foreground">–</span>;
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 text-xs">
      {pairs.map(([k, v]) => (
        <div key={k} className="contents">
          {k ? <dt className="text-muted-foreground">{k}:</dt> : <dt className="sr-only">wartość</dt>}
          <dd className={k ? "font-mono break-all whitespace-normal" : "col-span-2 font-mono break-all whitespace-normal"}>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function AuditPage() {
  const [action, setAction] = useState(ALL);
  const [page, setPage] = useState(0);
  const size = PAGE_SIZES[0];
  const q = useQuery({
    queryKey: ["admin-audit", action, page],
    queryFn: () => api.audit({ action: action === ALL ? undefined : action, limit: size, offset: page * size }),
    placeholderData: keepPreviousData,
  });
  const pages = q.data ? Math.max(1, Math.ceil(q.data.total / size)) : 1;
  return (
    <>
      <PageHeader title="Dziennik zmian" description="Każda operacja administracyjna z wartościami przed i po (nigdy PIN ani hasło) oraz pobrania chronionych plików przez użytkowników." />
      <div className="mb-4 flex max-w-xs flex-col gap-1.5">
        <Label htmlFor="audit-action">Akcja</Label>
        <Select value={action} onValueChange={(v) => { setAction(v); setPage(0); }}>
          <SelectTrigger id="audit-action"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>Wszystkie</SelectItem>
            {Object.entries(ACTION_PL).map(([k, l]) => <SelectItem key={k} value={k}>{l}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <Card>
        <CardContent className="p-0">
          {q.isPending ? (
            <div className="flex flex-col gap-2 p-5">{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-9 w-full" />)}</div>
          ) : q.isError ? (
            <div className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></div>
          ) : q.data.items.length === 0 ? (
            <div className="p-5"><EmptyState title="Brak wpisów w dzienniku" /></div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Czas</TableHead>
                  <TableHead>Administrator</TableHead>
                  <TableHead>Akcja</TableHead>
                  <TableHead>Cel</TableHead>
                  <TableHead>Poprzednio</TableHead>
                  <TableHead>Teraz</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.items.map((e) => (
                  <TableRow key={e.id}>
                    <TableCell className="tabular-nums">{fmtTime(e.created_at)}</TableCell>
                    <TableCell>{e.admin_login ?? "–"}</TableCell>
                    <TableCell>{ACTION_PL[e.action] ?? e.action}</TableCell>
                    <TableCell className="font-mono text-xs">{e.target ?? "–"}</TableCell>
                    <TableCell className="min-w-48 max-w-80 align-top"><KeyValues value={e.old_value} /></TableCell>
                    <TableCell className="min-w-48 max-w-80 align-top"><KeyValues value={e.new_value} /></TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
      {q.data && q.data.total > 0 && (
        <div className="mt-3 flex items-center justify-between text-sm text-muted-foreground">
          <span>{count(q.data.total, WPIS)} · strona {page + 1} z {pages}</span>
          <div className="flex gap-1">
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p - 1)} disabled={page === 0} aria-label="Poprzednia strona"><ChevronLeft /></Button>
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages} aria-label="Następna strona"><ChevronRight /></Button>
          </div>
        </div>
      )}
    </>
  );
}
