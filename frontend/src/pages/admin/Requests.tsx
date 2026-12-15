import { useState } from "react";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronLeft, ChevronRight, Loader2, RotateCcw, X } from "lucide-react";
import { toast } from "sonner";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { TONE_BADGE } from "@/lib/colors";
import { PAGE_SIZES } from "@/lib/constants";
import { REQUEST_KIND_PL, REQUEST_STATUS_PL, REQUEST_STATUS_TONE, requestNote, SAMPLE_REJECT_PL } from "@/lib/enrollRequests";
import { errorMessage } from "@/lib/errors";
import { fmtNumber, fmtTime, METHOD_PL } from "@/lib/format";
import { count, PROBKA, WNIOSEK } from "@/lib/plural";
import type { AdminEnrollRequest, AdminUser } from "@/lib/types";
import { SampleDialog } from "@/pages/admin/Users";

const ALL = "all";
type Decision = { req: AdminEnrollRequest; action: "approve" | "reject" };

export function RequestsPage() {
  const [status, setStatus] = useState<string>(ALL);
  const [page, setPage] = useState(0);
  const [decide, setDecide] = useState<Decision | null>(null);
  const [reenrollFor, setReenrollFor] = useState<AdminUser | null>(null);
  const size = PAGE_SIZES[0];
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["admin-enroll-requests", status, page],
    queryFn: () => api.enrollRequests({ status: status === ALL ? undefined : status, limit: size, offset: page * size }),
    placeholderData: keepPreviousData,
  });
  const users = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const refresh = () => {
    void qc.invalidateQueries({ queryKey: ["admin-enroll-requests"] });
    void qc.invalidateQueries({ queryKey: ["admin-users"] });
  };
  const pages = q.data ? Math.max(1, Math.ceil(q.data.total / size)) : 1;
  const userOf = (id: number) => users.data?.find((u) => u.id === id) ?? null;

  return (
    <>
      <PageHeader
        title="Wnioski"
        description="Wnioski użytkowników o dogranie próbki głosu (z sesji otwartej głosem, próbka przeszła weryfikację) i o ponowną rejestrację przy stanowisku. Nagrania nie są przechowywane, tylko embedding."
      />
      <div className="mb-4 flex max-w-xs flex-col gap-1.5">
        <Label htmlFor="req-status">Status</Label>
        <Select value={status} onValueChange={(v) => { setStatus(v); setPage(0); }}>
          <SelectTrigger id="req-status"><SelectValue /></SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL}>Wszystkie</SelectItem>
            {Object.entries(REQUEST_STATUS_PL).map(([k, l]) => <SelectItem key={k} value={k}>{l}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <Card>
        <CardContent className="p-0">
          {q.isPending ? (
            <div className="flex flex-col gap-2 p-5">{Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-10 w-full" />)}</div>
          ) : q.isError ? (
            <div className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></div>
          ) : q.data.items.length === 0 ? (
            <div className="p-5"><EmptyState title="Brak wniosków" /></div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Złożono</TableHead>
                  <TableHead>Użytkownik</TableHead>
                  <TableHead>Rodzaj</TableHead>
                  <TableHead>Sesja</TableHead>
                  <TableHead className="text-right" title="Cosinus próbki wobec wzorca z chwili złożenia wniosku / próg API; poniżej CM / próg CM (gdy włączony)">Wynik / próg</TableHead>
                  <TableHead className="text-right">Mowa</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Decyzja</TableHead>
                  <TableHead className="text-right">Akcje</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.items.map((r) => (
                  <TableRow key={r.id}>
                    <TableCell className="tabular-nums">{fmtTime(r.created_at)}</TableCell>
                    <TableCell className="font-medium">{r.user_name}</TableCell>
                    <TableCell>{REQUEST_KIND_PL[r.kind]}</TableCell>
                    <TableCell>{METHOD_PL[r.session_method] ?? r.session_method}</TableCell>
                    <TableCell className="text-right tabular-nums">
                      {r.score === null ? "–" : <>{fmtNumber(r.score)} <span className="text-muted-foreground">/ {fmtNumber(r.threshold)}</span></>}
                      {r.cm_score !== null && <span className="block text-xs">CM {fmtNumber(r.cm_score)} <span className="text-muted-foreground">/ {fmtNumber(r.cm_threshold)}</span></span>}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{r.speech_seconds === null ? "–" : `${fmtNumber(r.speech_seconds, 1)} s`}</TableCell>
                    <TableCell>
                      <div className="flex flex-col gap-0.5">
                        <Badge variant={TONE_BADGE[REQUEST_STATUS_TONE[r.status]]}>{REQUEST_STATUS_PL[r.status]}</Badge>
                        {r.status === "pending" && <span className="text-xs text-muted-foreground">do {fmtTime(r.expires_at)}</span>}
                      </div>
                    </TableCell>
                    <TableCell className="min-w-48 max-w-80 text-sm whitespace-normal">
                      {r.decided_at ? (
                        <>
                          <span className="tabular-nums">{fmtTime(r.decided_at)}</span>
                          {r.decided_by_login && <span className="text-muted-foreground"> · {r.decided_by_login}</span>}
                          {r.note && <span className="block text-muted-foreground">{requestNote(r.note)}</span>}
                          {r.reject_reason && <span className="block text-destructive">Powód: {SAMPLE_REJECT_PL[r.reject_reason] ?? r.reject_reason}</span>}
                        </>
                      ) : "–"}
                    </TableCell>
                    <TableCell>
                      {r.status === "pending" && (
                        <div className="flex justify-end gap-1">
                          {r.kind === "add_sample" ? (
                            <Button variant="ghost" size="sm" onClick={() => setDecide({ req: r, action: "approve" })} aria-label={`Zatwierdź wniosek ${r.user_name}`}>
                              <Check /> <span className="hidden xl:inline">Zatwierdź</span>
                            </Button>
                          ) : (
                            <Button variant="ghost" size="sm" onClick={() => setReenrollFor(userOf(r.user_id))} disabled={!userOf(r.user_id)} aria-label={`Zarejestruj od nowa ${r.user_name}`}>
                              <RotateCcw /> <span className="hidden xl:inline">Zarejestruj od nowa</span>
                            </Button>
                          )}
                          <Button variant="ghost" size="sm" className="text-destructive hover:text-destructive" onClick={() => setDecide({ req: r, action: "reject" })} aria-label={`Odrzuć wniosek ${r.user_name}`}>
                            <X /> <span className="hidden xl:inline">Odrzuć</span>
                          </Button>
                        </div>
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
      {q.data && q.data.total > 0 && (
        <div className="mt-3 flex items-center justify-between text-sm text-muted-foreground">
          <span>{count(q.data.total, WNIOSEK)} · strona {page + 1} z {pages}</span>
          <div className="flex gap-1">
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p - 1)} disabled={page === 0} aria-label="Poprzednia strona"><ChevronLeft /></Button>
            <Button variant="outline" size="icon" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages} aria-label="Następna strona"><ChevronRight /></Button>
          </div>
        </div>
      )}
      <DecisionDialog decision={decide} onClose={() => setDecide(null)} onDone={refresh} />
      <SampleDialog target={reenrollFor && { user: reenrollFor, mode: "reenroll" }} onClose={() => setReenrollFor(null)} onDone={refresh} />
    </>
  );
}

function DecisionDialog({ decision, onClose, onDone }: { decision: Decision | null; onClose: () => void; onDone: () => void }) {
  const [note, setNote] = useState("");
  const approve = decision?.action === "approve";
  const req = decision?.req;
  const m = useMutation({
    /** Returns the new sample count after an approval, null after a rejection. */
    mutationFn: async () => {
      if (approve) return (await api.approveRequest(req?.id ?? 0, note.trim())).n_embeddings;
      await api.rejectRequest(req?.id ?? 0, note.trim());
      return null;
    },
    onSuccess: (n) => {
      toast.success(n !== null
        ? `Dopisano próbkę dla ${req?.user_name}: teraz ${count(n, PROBKA)}.`
        : `Odrzucono wniosek ${req?.user_name}.`);
      close();
      onDone();
    },
  });
  const close = () => {
    setNote("");
    m.reset();
    onClose();
  };
  return (
    <Dialog open={decision !== null} onOpenChange={(o) => !o && !m.isPending && close()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{approve ? "Zatwierdź" : "Odrzuć"} wniosek: {req?.user_name}</DialogTitle>
          <DialogDescription>
            {approve
              ? "Embedding próbki zostanie dopisany do wzorca (średnia wszystkich próbek), tak jak „Dodaj próbkę”. Nagrania nie można odsłuchać: przeszło weryfikację wobec obecnego wzorca w sesji otwartej głosem."
              : req?.kind === "add_sample"
                ? "Wzorzec głosu się nie zmieni, a zapisany embedding próbki zostanie usunięty. Notatkę zobaczy użytkownik."
                : "Wzorzec głosu się nie zmieni. Notatkę zobaczy użytkownik."}
          </DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-2">
          <Label htmlFor="req-note">Notatka (opcjonalnie)</Label>
          <Input id="req-note" value={note} onChange={(e) => setNote(e.target.value)} placeholder={approve ? "" : "np. zgłoś się przy stanowisku"} />
        </div>
        {m.isError && <p className="text-sm text-destructive" role="alert">{errorMessage(m.error)}</p>}
        <DialogFooter>
          <Button type="button" variant="outline" onClick={close} disabled={m.isPending}>Anuluj</Button>
          <Button variant={approve ? "default" : "destructive"} onClick={() => m.mutate()} disabled={m.isPending}>
            {m.isPending ? <Loader2 className="animate-spin" /> : approve ? <Check /> : <X />} {approve ? "Zatwierdź" : "Odrzuć"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
