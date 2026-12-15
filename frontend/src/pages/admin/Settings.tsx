import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Info, Loader2, RotateCcw, Save } from "lucide-react";
import { toast } from "sonner";
import { PathText } from "@/components/PathText";
import { ErrorState, PageHeader } from "@/components/States";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { errorMessage } from "@/lib/errors";
import { fmtNumber } from "@/lib/format";
import { count, ZMIANA } from "@/lib/plural";
import { SETTING_FIELDS as FIELDS, toDraft, validateSettings, type Draft } from "@/lib/settingsForm";
import type { AdminSettings, SettingKey } from "@/lib/types";

export function SettingsPage() {
  const q = useQuery({ queryKey: ["admin-settings"], queryFn: api.settings });
  if (q.isError) return <ErrorState error={q.error} onRetry={() => q.refetch()} />;
  if (!q.data) return <><PageHeader title="Ustawienia" /><Skeleton className="h-96 w-full" /></>;
  return <SettingsForm s={q.data} />;
}

function SettingsForm({ s }: { s: AdminSettings }) {
  const [draft, setDraft] = useState<Draft>(() => toDraft(s.values));
  const qc = useQueryClient();

  const save = useMutation({
    mutationFn: (changes: Partial<Record<SettingKey, number>>) => api.putSettings(changes),
    onSuccess: (r) => {
      qc.setQueryData(["admin-settings"], r);
      setDraft(toDraft(r.values));
      toast.success(r.changed?.length ? `Zapisano ${count(r.changed.length, ZMIANA)}.` : "Brak zmian do zapisania.");
    },
    onError: (e) => toast.error(errorMessage(e)),
  });

  const errs = validateSettings(draft, s);
  const changes = Object.fromEntries(FIELDS.filter((f) => Number(draft[f.key]) !== s.values[f.key]).map((f) => [f.key, Number(draft[f.key])])) as Partial<Record<SettingKey, number>>;
  const dirty = Object.keys(changes).length > 0;
  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!Object.keys(errs).length && dirty) save.mutate(changes);
  };
  const b = s.biometric;

  return (
    <>
      <PageHeader title="Ustawienia" description="Polityka blokad, sesji i długości PIN-u. Każda zmiana trafia do dziennika zmian." />
      <div className="grid gap-6 xl:grid-cols-[1fr_24rem]">
        <Card>
          <form onSubmit={onSubmit} noValidate>
            <CardHeader>
              <CardTitle>Limity i sesje</CardTitle>
              <CardDescription>Zakresy dozwolonych wartości pochodzą z serwera (config.yaml, auth.settings).</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-5 sm:grid-cols-2">
              {FIELDS.map((f) => {
                const r = s.ranges[f.key];
                const err = errs[f.key];
                return (
                  <div key={f.key} className="flex flex-col gap-1.5">
                    <Label htmlFor={`s-${f.key}`}>{f.label}{f.unit && <span className="font-normal text-muted-foreground">({f.unit})</span>}</Label>
                    <Input
                      id={`s-${f.key}`}
                      type="number"
                      inputMode="numeric"
                      min={r.min}
                      max={r.max}
                      step={1}
                      value={draft[f.key]}
                      onChange={(e) => setDraft({ ...draft, [f.key]: e.target.value })}
                      aria-invalid={Boolean(err)}
                      aria-describedby={`s-${f.key}-help`}
                    />
                    <p id={`s-${f.key}-help`} className={err ? "text-xs text-destructive" : "text-xs text-muted-foreground"}>
                      {err ?? `${f.help} Zakres ${r.min}–${r.max}, domyślnie ${s.defaults[f.key]}.`}
                    </p>
                  </div>
                );
              })}
            </CardContent>
            <CardFooter className="justify-between">
              <Button type="button" variant="ghost" onClick={() => setDraft(toDraft(s.defaults))}><RotateCcw /> Wartości domyślne</Button>
              <Button type="submit" disabled={!dirty || Object.keys(errs).length > 0 || save.isPending}>
                {save.isPending ? <Loader2 className="animate-spin" /> : <Save />} Zapisz
              </Button>
            </CardFooter>
          </form>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Parametry biometryczne</CardTitle>
            <CardDescription>Tylko do odczytu.</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
              <dt className="text-muted-foreground">Model mówcy</dt><dd className="break-all">{b.speaker_model}</dd>
              <dt className="text-muted-foreground">Próg mówcy</dt><dd className="tabular-nums">{fmtNumber(b.speaker_threshold)}</dd>
              <dt className="text-muted-foreground">Źródło progu</dt><dd className="min-w-0"><PathText path={b.threshold_source} /></dd>
              <dt className="text-muted-foreground">ASR</dt><dd>Whisper {b.asr_model}</dd>
              <dt className="text-muted-foreground">Detekcja odtworzenia</dt><dd>{b.replay_enabled ? "włączona" : "wyłączona"}</dd>
              {b.replay_enabled && <><dt className="text-muted-foreground">Próg CM</dt><dd className="tabular-nums">{fmtNumber(b.cm_threshold)}</dd></>}
              {b.cm_model_path && <><dt className="text-muted-foreground">Model CM</dt><dd className="min-w-0"><PathText path={b.cm_model_path} /></dd></>}
              <dt className="text-muted-foreground">Ważność wyzwania</dt><dd>{fmtNumber(b.challenge_ttl_seconds, 0)} s</dd>
              <dt className="text-muted-foreground">Długość ciągu cyfr</dt><dd>{b.digit_string_length}</dd>
            </dl>
            <p className="flex gap-2 rounded-md bg-muted/60 p-3 text-xs text-muted-foreground">
              <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              Progi wybrano na zbiorze deweloperskim w ewaluacji offline (results/) i są zapisane w config.yaml. Zmiana z panelu unieważniłaby raportowane FAR, FRR i EER oraz porównywalność prób, dlatego decyzję biometryczną zmienia się tylko przez nową, powtarzalną ewaluację.
            </p>
          </CardContent>
        </Card>
      </div>
    </>
  );
}
