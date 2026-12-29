import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { reportTiming } from "@/lib/timing";

const rec = { blob: new Blob(), seconds: 4, hints: [], clickedAt: 1000, stoppedAt: 5200 };

describe("reportTiming", () => {
  beforeEach(() => {
    vi.stubGlobal("requestAnimationFrame", (cb: (t: number) => void) => { cb(0); return 0; });
    vi.spyOn(performance, "now").mockReturnValue(7500);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("sends nested times in seconds, tied to the attempt's nonce", async () => {
    const send = vi.spyOn(api, "attemptTiming").mockResolvedValue(undefined);
    await reportTiming("n1", rec, 5300, 7400);
    const t = send.mock.calls[0]![0];
    expect(t.nonce).toBe("n1");
    expect([t.recording_s, t.request_s, t.stop_to_decision_s, t.click_to_decision_s]).toEqual([4, 2.1, 2.3, 6.5]);
  });

  it("never throws: a lost measurement must not affect the login", async () => {
    vi.spyOn(api, "attemptTiming").mockRejectedValue(new Error("offline"));
    await expect(reportTiming("n1", rec, 5300, 7400)).resolves.toBeUndefined();
  });
});
