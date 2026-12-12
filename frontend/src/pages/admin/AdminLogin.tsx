import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router";
import { useQueryClient } from "@tanstack/react-query";
import { Loader2, LogIn, ShieldCheck } from "lucide-react";
import { UserLayout } from "@/components/UserLayout";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";
import { errorMessage } from "@/lib/errors";

export function AdminLoginPage() {
  const [login, setLogin] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();
  const qc = useQueryClient();

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.adminLogin(login.trim(), password);
      setPassword("");
      await qc.invalidateQueries({ queryKey: ["admin-me"] });
      navigate("/panel");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <UserLayout>
      <div className="mx-auto flex w-full max-w-sm flex-1 flex-col justify-center">
        <Card>
          <CardHeader>
            <div className="mb-2 flex size-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <ShieldCheck className="size-5" aria-hidden="true" />
            </div>
            <CardTitle className="text-xl">Panel administratora</CardTitle>
            <CardDescription>Zaloguj się loginem i hasłem administratora.</CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={onSubmit} className="flex flex-col gap-4">
              <div className="flex flex-col gap-2">
                <Label htmlFor="admin-login">Login</Label>
                <Input id="admin-login" value={login} onChange={(e) => setLogin(e.target.value)} autoComplete="username" autoFocus required />
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="admin-password">Hasło</Label>
                <Input id="admin-password" type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" required />
              </div>
              {error && <p className="text-sm text-destructive" role="alert">{error}</p>}
              <Button type="submit" disabled={busy || !login.trim() || !password}>
                {busy ? <Loader2 className="animate-spin" /> : <LogIn />} Zaloguj
              </Button>
              <p className="text-center text-xs text-muted-foreground">
                Konto administratora tworzy się poleceniem <code className="font-mono">python -m src.api.admin create-admin</code>. <Link to="/" className="underline-offset-4 hover:underline">Logowanie użytkownika</Link>
              </p>
            </form>
          </CardContent>
        </Card>
      </div>
    </UserLayout>
  );
}
