import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router";
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, ChevronLeft, ChevronRight, History, KeyRound, Loader2, LogOut, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { EmptyState, ErrorState } from "@/components/States";
import { UserLayout } from "@/components/UserLayout";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, ApiError } from "@/lib/api";
import { errorMessage, isUnauthorized, loginFailure } from "@/lib/errors";
import { fmtTime, LOGGED_IN_PL, METHOD_PL } from "@/lib/format";
import { attemptsLeft, count, failedAttempts, PROBA } from "@/lib/plural";
import type { Me } from "@/lib/types";

const HISTORY_PAGE = 10;

export function DashboardPage() {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, retry: false });
  const navigate = useNavigate();
  const qc = useQueryClient();
  const logout = useMutation({
    mutationFn: api.logout,
    onSettled: () => {
      qc.removeQueries({ queryKey: ["me"] });
      qc.removeQueries({ queryKey: ["my-attempts"] });
      navigate("/");
    },
  });

  if (me.isError && isUnauthorized(me.error)) return <Navigate to="/" replace />;

  return (
    <UserLayout
      actions={
        me.data && (
          <Button variant="ghost" size="sm" onClick={() => logout.mutate()} disabled={logout.isPending}>
            <LogOut /> Wyloguj
          </Button>
        )
      }
    >
      {me.isPending ? (
        <div className="flex flex-col gap-4">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-48 w-full" />
        </div>
      ) : me.isError ? (
        <ErrorState error={me.error} onRetry={() => me.refetch()} />
      ) : (
        <div className="flex flex-col gap-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Witaj, {me.data.name}</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              {LOGGED_IN_PL[me.data.method] ?? me.data.method} · sesja ważna do {fmtTime(me.data.expires_at)}
            </p>
          </div>
          <SinceLastLogin me={me.data} />
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_22rem] [&>*]:min-w-0">
            <AccessHistory />
            <ChangePin onLocked={() => navigate("/")} />
          </div>
        </div>
      )}
    </UserLayout>
  );
}

/** Failed logins between the previous and this login (count only, no scores or reasons). */
function SinceLastLogin({ me }: { me: Me }) {
  const n = me.failed_since_last_login;
  if (n === null || n === undefined) return null;
  const prev = me.previous_login_at ? ` Poprzednie logowanie: ${fmtTime(me.previous_login_at)}.` : "";
  if (n === 0) {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <ShieldCheck className="size-4 text-success" aria-hidden="true" /> Od ostatniego logowania nie było nieudanych prób.{prev}
      </p>
    );
  }
  return (
    <p className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-sm" role="status">
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-700 dark:text-warning" aria-hidden="true" />
      <span>Od ostatniego logowania {failedAttempts(n)} logowania.{prev} Jeśli to nie Ty, zmień PIN i powiadom administratora.</span>
    </p>
  );
}

function AccessHistory() {
  const [page, setPage] = useState(0);
  const q = useQuery({
    queryKey: ["my-attempts", page],
    queryFn: () => api.myAttempts(HISTORY_PAGE, page * HISTORY_PAGE),
    placeholderData: keepPreviousData,
  });
  const pages = q.data ? Math.max(1, Math.ceil(q.data.total / HISTORY_PAGE)) : 1;
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><History className="size-4" aria-hidden="true" /> Historia dostępu</CardTitle>
        <CardDescription>Twoje próby logowania (głos i PIN).</CardDescription>
      </CardHeader>
      <CardContent>
        {q.isPending ? (
          <div className="flex flex-col gap-2">{Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-9 w-full" />)}</div>
        ) : q.isError ? (
          <ErrorState error={q.error} onRetry={() => q.refetch()} />
        ) : q.data.items.length === 0 ? (
          <EmptyState title="Brak prób logowania" />
        ) : (
          <>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Czas</TableHead>
                  <TableHead>Metoda</TableHead>
                  <TableHead>Wynik</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {q.data.items.map((a) => (
                  <TableRow key={a.id}>
                    <TableCell className="tabular-nums">{fmtTime(a.created_at)}</TableCell>
                    <TableCell>{METHOD_PL[a.method]}</TableCell>
                    <TableCell>
                      <Badge variant={a.granted ? "success" : "destructive"}>{a.granted ? "Przyznany" : "Odmówiony"}</Badge>
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <div className="mt-3 flex items-center justify-between text-sm text-muted-foreground">
              <span>Strona {page + 1} z {pages} · {count(q.data.total, PROBA)}</span>
              <div className="flex gap-1">
                <Button variant="outline" size="icon" onClick={() => setPage((p) => p - 1)} disabled={page === 0} aria-label="Poprzednia strona"><ChevronLeft /></Button>
                <Button variant="outline" size="icon" onClick={() => setPage((p) => p + 1)} disabled={page + 1 >= pages} aria-label="Następna strona"><ChevronRight /></Button>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

function ChangePin({ onLocked }: { onLocked: () => void }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeat, setRepeat] = useState("");
  const [error, setError] = useState<string | null>(null);
  const qc = useQueryClient();
  const m = useMutation({
    mutationFn: () => api.changePin(current, next),
    onSuccess: () => {
      toast.success("PIN został zmieniony.");
      setCurrent("");
      setNext("");
      setRepeat("");
      setError(null);
    },
    onError: (e) => {
      const f = loginFailure(e);
      if (f?.next_step === "locked") {
        toast.error("Konto zostało zablokowane po zbyt wielu błędnych PIN-ach.");
        qc.removeQueries({ queryKey: ["me"] });
        onLocked();
        return;
      }
      const left = e instanceof ApiError ? e.body.attempts_remaining : undefined;
      setError(typeof left === "number" ? `Nieprawidłowy obecny PIN. ${attemptsLeft(left)}.` : errorMessage(e));
    },
  });
  const mismatch = repeat.length > 0 && next !== repeat;
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (next !== repeat) return;
    m.mutate();
  };
  const digitsOnly = (v: string) => v.replace(/\D/g, "");
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><KeyRound className="size-4" aria-hidden="true" /> Zmiana PIN-u</CardTitle>
        <CardDescription>PIN służy jako zapasowa metoda logowania. Błędny obecny PIN liczy się jako nieudana próba.</CardDescription>
      </CardHeader>
      <CardContent>
        <form className="flex flex-col gap-4" onSubmit={onSubmit}>
          <div className="flex flex-col gap-2">
            <Label htmlFor="cur-pin">Obecny PIN</Label>
            <Input id="cur-pin" type="password" inputMode="numeric" autoComplete="current-password" value={current} onChange={(e) => setCurrent(digitsOnly(e.target.value))} required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="new-pin">Nowy PIN</Label>
            <Input id="new-pin" type="password" inputMode="numeric" autoComplete="new-password" value={next} onChange={(e) => setNext(digitsOnly(e.target.value))} required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="rep-pin">Powtórz nowy PIN</Label>
            <Input id="rep-pin" type="password" inputMode="numeric" autoComplete="new-password" value={repeat} onChange={(e) => setRepeat(digitsOnly(e.target.value))} aria-invalid={mismatch} aria-describedby="pin-help" required />
          </div>
          <p id="pin-help" className="text-xs text-muted-foreground">
            {mismatch ? <span className="text-destructive">PIN-y nie są takie same.</span> : "Unikaj powtórzeń (1111), sekwencji (1234) i popularnych PIN-ów."}
          </p>
          {error && <p className="text-sm text-destructive" role="alert">{error}</p>}
          <Button type="submit" disabled={m.isPending || !current || !next || mismatch}>
            {m.isPending && <Loader2 className="animate-spin" />} Zmień PIN
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
