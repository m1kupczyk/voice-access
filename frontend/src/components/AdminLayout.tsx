import { useState } from "react";
import { Navigate, NavLink, Outlet, useNavigate } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AudioLines, FlaskConical, Inbox, LayoutDashboard, ListChecks, LogOut, Menu, ScrollText, Settings, Table2, UserPlus, Users } from "lucide-react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { api, ApiError } from "@/lib/api";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/panel", label: "Pulpit", icon: LayoutDashboard, end: true },
  { to: "/panel/uzytkownicy", label: "Użytkownicy", icon: Users, end: true },
  { to: "/panel/uzytkownicy/nowy", label: "Nowy użytkownik", icon: UserPlus, end: true },
  { to: "/panel/wnioski", label: "Wnioski", icon: Inbox, end: true },
  { to: "/panel/proby", label: "Próby", icon: ListChecks, end: true },
  { to: "/panel/wyniki", label: "Wyniki ewaluacji", icon: Table2, end: true },
  { to: "/panel/ustawienia", label: "Ustawienia", icon: Settings, end: true },
  { to: "/panel/dziennik", label: "Dziennik zmian", icon: ScrollText, end: true },
  { to: "/panel/test", label: "Tryb testowy", icon: FlaskConical, end: true },
];

function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  // Pending enrollment requests (all users) as a badge on "Wnioski".
  const pending = useQuery({
    queryKey: ["admin-enroll-requests", "pending-count"],
    queryFn: () => api.enrollRequests({ status: "pending", limit: 1 }),
    refetchInterval: 60_000,
  }).data?.pending ?? 0;
  return (
    <nav aria-label="Panel administratora" className="flex flex-col gap-1">
      {NAV.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={onNavigate}
          className={({ isActive }) =>
            cn(
              "flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50",
              isActive ? "bg-primary/10 text-primary" : "text-muted-foreground hover:bg-accent hover:text-accent-foreground",
            )
          }
        >
          <Icon className="size-4" aria-hidden="true" /> {label}
          {to === "/panel/wnioski" && pending > 0 && (
            <span className="ml-auto rounded-full bg-primary px-1.5 text-xs font-semibold text-primary-foreground tabular-nums" aria-label={`oczekujące: ${pending}`}>{pending}</span>
          )}
        </NavLink>
      ))}
    </nav>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-2 px-3 font-semibold">
      <span className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
        <AudioLines className="size-4" aria-hidden="true" />
      </span>
      <span className="leading-tight">
        Kontrola dostępu
        <span className="block text-xs font-normal text-muted-foreground">Panel administratora</span>
      </span>
    </div>
  );
}

export function AdminLayout() {
  const me = useQuery({ queryKey: ["admin-me"], queryFn: api.adminMe, retry: false, refetchInterval: 60_000 });
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const logout = useMutation({
    mutationFn: api.adminLogout,
    onSettled: () => {
      qc.clear();
      navigate("/panel/login");
    },
  });

  if (me.isError && me.error instanceof ApiError && (me.error.status === 401 || me.error.status === 403)) {
    return <Navigate to="/panel/login" replace />;
  }

  return (
    <div className="flex min-h-dvh">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2">Przejdź do treści</a>
      <aside className="sticky top-0 hidden h-dvh w-60 shrink-0 flex-col gap-6 border-r bg-sidebar py-5 lg:flex">
        <Brand />
        <div className="px-3"><NavItems /></div>
      </aside>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="top-0 left-0 h-dvh max-w-72 translate-x-0 translate-y-0 content-start rounded-none border-r p-4">
          <DialogTitle className="sr-only">Menu</DialogTitle>
          <DialogDescription className="sr-only">Nawigacja panelu administratora</DialogDescription>
          <Brand />
          <NavItems onNavigate={() => setOpen(false)} />
        </DialogContent>
      </Dialog>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-2 border-b bg-background/80 px-4 backdrop-blur">
          <Button variant="ghost" size="icon" className="lg:hidden" onClick={() => setOpen(true)} aria-label="Otwórz menu">
            <Menu />
          </Button>
          <div className="flex-1" />
          {me.isPending ? <Skeleton className="h-5 w-24" /> : me.data && <span className="hidden text-sm text-muted-foreground sm:inline">{me.data.name}</span>}
          <ThemeToggle />
          <Button variant="ghost" size="sm" onClick={() => logout.mutate()} disabled={logout.isPending}>
            <LogOut /> <span className="hidden sm:inline">Wyloguj</span>
          </Button>
        </header>
        <main id="main" className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {me.isPending ? <Skeleton className="h-40 w-full" /> : <Outlet />}
        </main>
      </div>
    </div>
  );
}
