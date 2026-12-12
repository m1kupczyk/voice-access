import { useState, type FormEvent } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, KeyRound, Loader2, Trash2, Unlock, UserPlus } from "lucide-react";
import { toast } from "sonner";
import { EmptyState, ErrorState, PageHeader } from "@/components/States";
import { StatusBadge } from "@/components/StatusBadge";
import { Badge } from "@/components/ui/badge";
import { AlertDialog, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api } from "@/lib/api";
import { errorMessage } from "@/lib/errors";
import { TONE_BADGE } from "@/lib/colors";
import { fmtTime, METHOD_PL } from "@/lib/format";
import { count, REKORD } from "@/lib/plural";
import type { AdminUser } from "@/lib/types";

export function UsersPage() {
  const q = useQuery({ queryKey: ["admin-users"], queryFn: api.users });
  const qc = useQueryClient();
  const [resetFor, setResetFor] = useState<AdminUser | null>(null);
  const [deleteFor, setDeleteFor] = useState<AdminUser | null>(null);
  const refresh = () => qc.invalidateQueries({ queryKey: ["admin-users"] });

  const unlock = useMutation({
    mutationFn: (u: AdminUser) => api.unlockUser(u.id),
    onSuccess: (_, u) => {
      toast.success(`Odblokowano konto ${u.name}.`);
      void refresh();
    },
    onError: (e) => toast.error(errorMessage(e)),
  });

  return (
    <>
      <PageHeader
        title="Użytkownicy"
        description="Stan kont, liczniki nieudanych prób i nagrania wzorcowe."
        actions={
          <Button asChild>
            <Link to="/panel/uzytkownicy/nowy"><UserPlus /> Nowy użytkownik</Link>
          </Button>
        }
      />
      <Card>
        <CardContent className="p-0">
          {q.isPending ? (
            <div className="flex flex-col gap-2 p-5">{Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-10 w-full" />)}</div>
          ) : q.isError ? (
            <div className="p-5"><ErrorState error={q.error} onRetry={() => q.refetch()} /></div>
          ) : q.data.length === 0 ? (
            <div className="p-5">
              <EmptyState title="Brak użytkowników">
                <Link to="/panel/uzytkownicy/nowy" className="text-primary underline-offset-4 hover:underline">Zarejestruj pierwszego użytkownika</Link>
              </EmptyState>
            </div>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>ID</TableHead>
                  <TableHead>Nazwa</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead className="text-right">Nieudane (głos / PIN)</TableHead>
                  <TableHead>PIN</TableHead>
                  <TableHead className="text-right">Nagrania wzorcowe</TableHead>
                  <TableHead>Ostatnia próba</TableHead>
                  <TableHead className="text-right">Akcje</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.map((u) => (
                  <TableRow key={u.id}>
                    <TableCell className="tabular-nums text-muted-foreground">{u.id}</TableCell>
                    <TableCell className="font-medium">{u.name}</TableCell>
                    <TableCell>
                      <div className="flex flex-col gap-0.5">
                        <StatusBadge state={u.auth_state} />
                        {u.auth_state === "locked" && (
                          <span className="text-xs text-muted-foreground">{u.locked_until ? `do ${fmtTime(u.locked_until)}` : "do odblokowania"}</span>
                        )}
                      </div>
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{u.voice_failures} / {u.pin_failures}</TableCell>
                    <TableCell>
                      {u.has_pin ? "ustawiony" : (
                        <Badge variant={TONE_BADGE.warn} title="Bez PIN-u konto po limicie prób głosowych zostanie zablokowane do odblokowania przez administratora.">
                          <AlertTriangle aria-hidden="true" /> Brak PIN-u
                        </Badge>
                      )}
                    </TableCell>
                    <TableCell className="text-right tabular-nums">{u.n_embeddings}</TableCell>
                    <TableCell className="text-sm">
                      {u.last_attempt_at ? <>{fmtTime(u.last_attempt_at)} <span className="text-muted-foreground">({METHOD_PL[u.last_attempt_kind ?? ""] ?? "–"})</span></> : "–"}
                    </TableCell>
                    <TableCell>
                      <div className="flex justify-end gap-1">
                        <Button variant="ghost" size="sm" onClick={() => unlock.mutate(u)} disabled={u.auth_state === "active" || unlock.isPending} aria-label={`Odblokuj ${u.name}`}>
                          <Unlock /> <span className="hidden xl:inline">Odblokuj</span>
                        </Button>
                        <Button variant={u.has_pin ? "ghost" : "outline"} size="sm" onClick={() => setResetFor(u)} aria-label={`${u.has_pin ? "Ustaw nowy PIN" : "Ustaw PIN"} dla ${u.name}`}>
                          <KeyRound /> <span className={u.has_pin ? "hidden xl:inline" : undefined}>{u.has_pin ? "Reset PIN" : "Ustaw PIN"}</span>
                        </Button>
                        <Button variant="ghost" size="sm" className="text-destructive hover:text-destructive" onClick={() => setDeleteFor(u)} aria-label={`Usuń ${u.name}`}>
                          <Trash2 /> <span className="hidden xl:inline">Usuń</span>
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>
      <ResetPinDialog user={resetFor} onClose={() => setResetFor(null)} onDone={refresh} />
      <DeleteDialog user={deleteFor} onClose={() => setDeleteFor(null)} onDone={refresh} />
    </>
  );
}

function ResetPinDialog({ user, onClose, onDone }: { user: AdminUser | null; onClose: () => void; onDone: () => void }) {
  const [pin, setPin] = useState("");
  const [repeat, setRepeat] = useState("");
  const m = useMutation({
    mutationFn: () => api.resetPin(user?.id ?? 0, pin),
    onSuccess: () => {
      toast.success(`Ustawiono ${user?.has_pin ? "nowy " : ""}PIN dla ${user?.name}. Sesje użytkownika zostały unieważnione.`);
      close();
      onDone();
    },
  });
  const close = () => {
    setPin("");
    setRepeat("");
    m.reset();
    onClose();
  };
  const mismatch = repeat.length > 0 && pin !== repeat;
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (pin === repeat) m.mutate();
  };
  return (
    <Dialog open={user !== null} onOpenChange={(o) => !o && close()}>
      <DialogContent>
        <form onSubmit={onSubmit} className="flex flex-col gap-4">
          <DialogHeader>
            <DialogTitle>{user?.has_pin ? "Nowy PIN" : "Ustaw PIN"}: {user?.name}</DialogTitle>
            <DialogDescription>
              {user?.has_pin ? "" : "To konto nie ma PIN-u, więc po limicie prób głosowych zostałoby zablokowane. "}
              PIN wybiera użytkownik przy stanowisku. Licznik błędnych PIN-ów zostanie wyzerowany, a aktywne sesje unieważnione.
            </DialogDescription>
          </DialogHeader>
          <div className="flex flex-col gap-2">
            <Label htmlFor="reset-pin">Nowy PIN</Label>
            <Input id="reset-pin" type="password" inputMode="numeric" autoComplete="new-password" value={pin} onChange={(e) => setPin(e.target.value.replace(/\D/g, ""))} required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="reset-pin2">Powtórz PIN</Label>
            <Input id="reset-pin2" type="password" inputMode="numeric" autoComplete="new-password" value={repeat} onChange={(e) => setRepeat(e.target.value.replace(/\D/g, ""))} aria-invalid={mismatch} required />
            {mismatch && <p className="text-xs text-destructive">PIN-y nie są takie same.</p>}
          </div>
          {m.isError && <p className="text-sm text-destructive" role="alert">{errorMessage(m.error)}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={close}>Anuluj</Button>
            <Button type="submit" disabled={m.isPending || !pin || pin !== repeat}>
              {m.isPending && <Loader2 className="animate-spin" />} Ustaw PIN
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function DeleteDialog({ user, onClose, onDone }: { user: AdminUser | null; onClose: () => void; onDone: () => void }) {
  const m = useMutation({
    mutationFn: () => api.deleteUser(user?.id ?? 0),
    onSuccess: (r) => {
      const n = Object.values(r.deleted).reduce((a, b) => a + b, 0);
      toast.success(`Usunięto użytkownika ${user?.name} (${count(n, REKORD)}, w tym próby głosowe: ${r.deleted.attempts ?? 0}).`);
      m.reset();
      onClose();
      onDone();
    },
    onError: (e) => toast.error(errorMessage(e)),
  });
  return (
    <AlertDialog open={user !== null} onOpenChange={(o) => !o && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Usunąć użytkownika {user?.name}?</AlertDialogTitle>
          <AlertDialogDescription asChild>
            <div className="flex flex-col gap-2">
              <p>Tej operacji nie można cofnąć. Kaskadowo zostaną usunięte:</p>
              <ul className="list-disc pl-5">
                <li><strong>wszystkie próby głosowe</strong> tego użytkownika (także z trybu testowego),</li>
                <li>zdarzenia PIN i logowania, sesje, wyzwania,</li>
                <li>nagrania wzorcowe (embeddingi).</li>
              </ul>
              <p>Statystyki na żywo, eksport CSV i <code className="font-mono">live_stats</code> przestaną je uwzględniać. Aby je zachować, najpierw wyeksportuj próby.</p>
            </div>
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Anuluj</AlertDialogCancel>
          <Button variant="destructive" onClick={() => m.mutate()} disabled={m.isPending}>
            {m.isPending ? <Loader2 className="animate-spin" /> : <Trash2 />} Usuń trwale
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
