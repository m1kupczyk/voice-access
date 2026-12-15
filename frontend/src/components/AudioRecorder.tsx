import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Mic, Square, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useHealth } from "@/hooks/useHealth";
import { useRecorder, type Recording } from "@/hooks/useRecorder";
import { fmtClock } from "@/lib/format";
import { HINT_PL } from "@/lib/quality";
import { cn } from "@/lib/utils";

export type RecordingKind = "challenge" | "enroll";

interface Props {
  kind: RecordingKind;
  onComplete: (rec: Recording) => void;
  disabled?: boolean;
  /** Text of the start button. */
  startLabel?: string;
  stopLabel?: string;
  className?: string;
}

/**
 * Microphone capture used on every page: same constraints, bitrate (/health) and formats,
 * live level meter and waveform, timer, cancel. Quality hints are advice only.
 */
export function AudioRecorder({ kind, onComplete, disabled, startLabel = "Nagrywaj", stopLabel = "Zatrzymaj", className }: Props) {
  const health = useHealth();
  if (health.isPending) return <Skeleton className="h-36 w-full" />;
  if (health.isError || !health.data) {
    return <p className="text-sm text-destructive" role="alert">Nie udało się pobrać konfiguracji nagrywania z serwera.</p>;
  }
  const q = health.data.quality_hints;
  return (
    <RecorderInner
      bitsPerSecond={health.data.audio_bits_per_second}
      thresholds={q}
      minSeconds={kind === "enroll" ? q.min_seconds_enroll : q.min_seconds_challenge}
      onComplete={onComplete}
      disabled={disabled}
      startLabel={startLabel}
      stopLabel={stopLabel}
      className={className}
    />
  );
}

interface InnerProps extends Omit<Props, "kind"> {
  bitsPerSecond: number;
  thresholds: Parameters<typeof useRecorder>[0]["thresholds"];
  minSeconds: number;
}

function RecorderInner({ bitsPerSecond, thresholds, minSeconds, onComplete, disabled, startLabel, stopLabel, className }: InnerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const meterRef = useRef<HTMLDivElement>(null);
  const [last, setLast] = useState<Recording | null>(null);

  const onFrame = useCallback((samples: Float32Array, level: number) => {
    if (meterRef.current) meterRef.current.style.transform = `scaleX(${level})`;
    const c = canvasRef.current;
    const g = c?.getContext("2d");
    if (!c || !g) return;
    const { width, height } = c;
    g.clearRect(0, 0, width, height);
    g.lineWidth = 2;
    g.strokeStyle = getComputedStyle(c).color;
    g.beginPath();
    const step = samples.length / width;
    for (let x = 0; x < width; x++) {
      const v = samples[Math.floor(x * step)] ?? 0;
      const y = (1 - v) * (height / 2);
      if (x === 0) g.moveTo(x, y);
      else g.lineTo(x, y);
    }
    g.stroke();
  }, []);

  const rec = useRecorder({ bitsPerSecond, thresholds, minSeconds, onFrame });
  const recording = rec.status === "recording";

  useEffect(() => {
    if (!recording) {
      if (meterRef.current) meterRef.current.style.transform = "scaleX(0)";
      const c = canvasRef.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    }
  }, [recording]);

  const handleStart = async () => {
    setLast(null);
    await rec.start();
  };
  const handleStop = async () => {
    const r = await rec.stop();
    if (r) {
      setLast(r);
      onComplete(r);
    }
  };

  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <div className="relative overflow-hidden rounded-lg border bg-muted/40">
        <canvas ref={canvasRef} width={600} height={96} className="block h-24 w-full text-primary" aria-hidden="true" />
        {!recording && (
          <div className="absolute inset-0 flex items-center justify-center px-4 text-center text-sm text-muted-foreground">
            {rec.status === "requesting" ? "Czekam na dostęp do mikrofonu…" : rec.status === "stopping" ? "Kończę nagrywanie…" : "Podgląd sygnału pojawi się podczas nagrywania"}
          </div>
        )}
      </div>
      <div className="flex items-center gap-3">
        <div className="h-2 flex-1 overflow-hidden rounded-full bg-muted" role="meter" aria-label="Poziom sygnału" aria-valuemin={0} aria-valuemax={1}>
          <div ref={meterRef} className="h-full w-full origin-left rounded-full bg-gradient-to-r from-success via-warning to-destructive transition-transform duration-75" style={{ transform: "scaleX(0)" }} />
        </div>
        <span className={cn("w-14 text-right font-mono text-sm tabular-nums", recording ? "text-destructive" : "text-muted-foreground")} aria-live="off">
          {recording && <span className="mr-1 inline-block size-2 animate-pulse rounded-full bg-destructive" aria-hidden="true" />}
          {fmtClock(rec.elapsed)}
        </span>
      </div>
      <div className="flex flex-wrap gap-2">
        {!recording ? (
          <Button onClick={handleStart} disabled={disabled || rec.status === "requesting" || rec.status === "stopping"} size="lg">
            <Mic /> {startLabel}
          </Button>
        ) : (
          <>
            <Button onClick={handleStop} size="lg" variant="destructive">
              <Square /> {stopLabel}
            </Button>
            <Button onClick={rec.cancel} size="lg" variant="outline">
              <X /> Anuluj
            </Button>
          </>
        )}
      </div>
      <div aria-live="polite" className="min-h-5 text-sm">
        {recording && <span className="sr-only">Trwa nagrywanie</span>}
        {rec.error && <p className="text-destructive" role="alert">{rec.error}</p>}
        {last && <QualityHints hints={last.hints} />}
      </div>
    </div>
  );
}

export function QualityHints({ hints }: { hints: Recording["hints"] }) {
  if (!hints.length) {
    return (
      <p className="flex items-center gap-2 text-success">
        <CheckCircle2 className="size-4" aria-hidden="true" /> Jakość nagrania wygląda dobrze.
      </p>
    );
  }
  return (
    <ul className="flex flex-col gap-1">
      {hints.map((h) => (
        <li key={h} className="flex items-start gap-2 text-amber-700 dark:text-warning">
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" /> {HINT_PL[h]}
        </li>
      ))}
    </ul>
  );
}
