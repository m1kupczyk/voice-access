import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Mic, MicOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useHealth } from "@/hooks/useHealth";
import { AUDIO_CONSTRAINTS, micErrorMessage } from "@/hooks/useRecorder";
import { MIC_CHECK_WINDOW_MS } from "@/lib/constants";
import { fmtNumber } from "@/lib/format";
import { accumulate, emptyStats, HINT_PL, meterLevel, qualityHints, type QualityHint } from "@/lib/quality";
import type { QualityHintThresholds } from "@/lib/types";

const ANALYSER_FFT = 2048;

interface Live {
  stream: MediaStream;
  ctx: AudioContext;
  raf: number;
}

/**
 * Microphone level check before a recording: nothing is recorded or sent. Same capture settings
 * as the recorder; hints use the /health thresholds (api.quality_hints) and are advice only.
 */
export function MicCheck() {
  const health = useHealth();
  if (!health.data) return null;
  return <MicCheckInner t={health.data.quality_hints} />;
}

function MicCheckInner({ t }: { t: QualityHintThresholds }) {
  const [status, setStatus] = useState<"idle" | "requesting" | "running">("idle");
  const [error, setError] = useState<string | null>(null);
  const [hints, setHints] = useState<QualityHint[] | null>(null);
  const meterRef = useRef<HTMLDivElement>(null);
  const live = useRef<Live | null>(null);

  const stop = useCallback(() => {
    const l = live.current;
    if (l) {
      cancelAnimationFrame(l.raf);
      l.stream.getTracks().forEach((tr) => tr.stop());
      void l.ctx.close().catch(() => undefined);
      live.current = null;
    }
    if (meterRef.current) meterRef.current.style.transform = "scaleX(0)";
    setStatus("idle");
  }, []);

  useEffect(() => stop, [stop]);

  const start = async () => {
    setError(null);
    setHints(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Ta przeglądarka nie udostępnia mikrofonu (wymagane https lub localhost).");
      return;
    }
    setStatus("requesting");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: AUDIO_CONSTRAINTS });
    } catch (e) {
      setStatus("idle");
      setError(micErrorMessage(e));
      return;
    }
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = ANALYSER_FFT;
    ctx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    let stats = emptyStats();
    let windowStart = performance.now();
    const l: Live = { stream, ctx, raf: 0 };
    const frame = () => {
      analyser.getFloatTimeDomainData(buf);
      accumulate(stats, buf, t.clip_level);
      if (meterRef.current) meterRef.current.style.transform = `scaleX(${meterLevel(buf)})`;
      if (performance.now() - windowStart >= MIC_CHECK_WINDOW_MS) {
        setHints(qualityHints(stats, Infinity, 0, t)); // level hints only: duration is not checked here
        stats = emptyStats();
        windowStart = performance.now();
      }
      l.raf = requestAnimationFrame(frame);
    };
    l.raf = requestAnimationFrame(frame);
    live.current = l;
    setStatus("running");
  };

  const running = status === "running";
  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-muted/30 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium">Test mikrofonu</span>
        {running ? (
          <Button type="button" variant="outline" size="sm" onClick={stop}><MicOff /> Zakończ test</Button>
        ) : (
          <Button type="button" variant="outline" size="sm" onClick={start} disabled={status === "requesting"}><Mic /> Sprawdź mikrofon</Button>
        )}
      </div>
      <div className="h-2 overflow-hidden rounded-full bg-muted" role="meter" aria-label="Poziom sygnału mikrofonu" aria-valuemin={0} aria-valuemax={1}>
        <div ref={meterRef} className="h-full w-full origin-left rounded-full bg-gradient-to-r from-success via-warning to-destructive transition-transform duration-75" style={{ transform: "scaleX(0)" }} />
      </div>
      <div aria-live="polite" className="text-sm">
        {error ? (
          <p className="text-destructive" role="alert">{error}</p>
        ) : running && hints === null ? (
          <p className="text-muted-foreground">Powiedz kilka słów normalnym głosem…</p>
        ) : running && hints && hints.length === 0 ? (
          <p className="flex items-center gap-2 text-success"><CheckCircle2 className="size-4" aria-hidden="true" /> Poziom sygnału w porządku.</p>
        ) : running && hints ? (
          <ul className="flex flex-col gap-1">
            {hints.map((h) => (
              <li key={h} className="flex items-start gap-2 text-amber-700 dark:text-warning"><AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" /> {HINT_PL[h]}</li>
            ))}
          </ul>
        ) : (
          <p className="text-xs text-muted-foreground">
            Nic nie jest nagrywane ani wysyłane. Mów normalnym głosem; nagranie cyfr powinno trwać co najmniej {fmtNumber(t.min_seconds_challenge, 1)} s.
          </p>
        )}
      </div>
    </div>
  );
}
