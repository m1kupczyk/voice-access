import { Link } from "react-router";
import { UserLayout } from "@/components/UserLayout";
import { Button } from "@/components/ui/button";

export function NotFoundPage() {
  return (
    <UserLayout>
      <div className="flex flex-1 flex-col items-center justify-center gap-3 text-center">
        <p className="text-5xl font-semibold text-muted-foreground">404</p>
        <h1 className="text-xl font-semibold">Nie znaleziono strony</h1>
        <Button asChild><Link to="/">Strona logowania</Link></Button>
      </div>
    </UserLayout>
  );
}
