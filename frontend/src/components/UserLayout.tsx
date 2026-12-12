import type { ReactNode } from "react";
import { Link } from "react-router";
import { AudioLines } from "lucide-react";
import { ThemeToggle } from "@/components/ThemeToggle";

export function UserLayout({ children, actions }: { children: ReactNode; actions?: ReactNode }) {
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="border-b bg-card/60 backdrop-blur">
        <div className="mx-auto flex h-14 w-full max-w-5xl items-center justify-between px-4">
          <Link to="/" className="flex items-center gap-2 font-semibold">
            <span className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <AudioLines className="size-4" aria-hidden="true" />
            </span>
            <span className="hidden sm:inline">Kontrola dostępu głosem</span>
            <span className="sm:hidden">Dostęp głosem</span>
          </Link>
          <div className="flex items-center gap-1">
            {actions}
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col px-4 py-8">{children}</main>
      <footer className="py-4 text-center text-xs text-muted-foreground">
        Prototyp pracy inżynierskiej · <Link className="underline-offset-4 hover:underline" to="/panel">Panel administratora</Link>
      </footer>
    </div>
  );
}
