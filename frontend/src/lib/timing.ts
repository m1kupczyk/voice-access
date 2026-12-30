import type { Recording } from "@/hooks/useRecorder";
import { api } from "@/lib/api";

/** Resolves once the browser has painted the current state (two animation frames). */
const painted = () => new Promise<number>((resolve) => {
  requestAnimationFrame(() => requestAnimationFrame(() => resolve(performance.now())));
});

/**
 * Reports how long an attempt took, after its result is on the screen. Statistics only: never
 * awaited by the login, and every failure is ignored. `sentAt`/`answeredAt`: performance.now().
 */
export async function reportTiming(nonce: string, rec: Recording, sentAt: number, answeredAt: number): Promise<void> {
  try {
    const shownAt = await painted();
    await api.attemptTiming({
      nonce,
      recording_s: rec.seconds,
      request_s: (answeredAt - sentAt) / 1000,
      stop_to_decision_s: (shownAt - rec.stoppedAt) / 1000,
      click_to_decision_s: (shownAt - rec.clickedAt) / 1000,
    });
  } catch {
    // no measurement for this attempt
  }
}
