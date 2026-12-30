import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, detailText, resetHealthCache } from "@/lib/api";
import { enrollHints, errorMessage, isUnauthorized, loginFailure } from "@/lib/errors";

const HEALTH = {
  status: "ok", speaker_model: "m", threshold: 0.5, threshold_source: "x", asr_model: "small",
  replay_enabled: true, audio_bits_per_second: 128000, scenarios: ["genuine"], csrf_header: "X-Voice-Access",
  quality_hints: { min_rms_dbfs: -45, clip_level: 0.99, max_clip_fraction: 0.001, min_seconds_challenge: 1.5, min_seconds_enroll: 20 },
};

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

describe("errorMessage", () => {
  it("maps exact server details to Polish", () => {
    expect(errorMessage(new ApiError(401, "authentication failed"))).toBe("Uwierzytelnienie nie powiodło się.");
    expect(errorMessage(new ApiError(403, "voice login not available"))).toMatch(/niedostępne/);
    expect(errorMessage(new ApiError(410, "challenge expired"))).toMatch(/wygasło/);
    expect(errorMessage(new ApiError(400, "no speech in the recording"))).toMatch(/mikrofon nie jest wyciszony/);
    expect(errorMessage(new ApiError(0, "network error"))).toBe("Brak połączenia z serwerem.");
  });

  it("maps parametrised details", () => {
    expect(errorMessage(new ApiError(422, "PIN must be 4-8 digits"))).toBe("PIN musi mieć od 4 do 8 cyfr.");
    expect(errorMessage(new ApiError(400, "audio too short: 0.42 s < 1.0 s"))).toBe("Nagranie jest za krótkie (0,42 s, minimum 1,0 s).");
    expect(errorMessage(new ApiError(422, "enrollment speech too short: 3.2 s < 15.0 s"))).toBe(
      "Za mało mowy w nagraniu (3,2 s, wymagane co najmniej 15,0 s, liczone bez ciszy i pauz). Nagraj dłuższą swobodną wypowiedź.",
    );
    expect(errorMessage(new ApiError(400, "cannot decode audio: invalid data"))).toMatch(/odczytać nagrania/);
    expect(errorMessage(new ApiError(404, "unknown user 7"))).toBe("Nie znaleziono użytkownika.");
  });

  it("falls back on status, then a generic message", () => {
    expect(errorMessage(new ApiError(503, "whatever"))).toMatch(/serwera/);
    expect(errorMessage(new ApiError(404, "nope"))).toBe("Nie znaleziono.");
    expect(errorMessage(new Error("x"))).toBe("Wystąpił nieoczekiwany błąd.");
    expect(errorMessage("x")).toBe("Wystąpił nieoczekiwany błąd.");
  });

  it("validation lists become text", () => {
    expect(detailText([{ msg: "a" }, { msg: "b" }])).toBe("a; b");
    expect(detailText(undefined)).toBe("");
  });
});

describe("loginFailure", () => {
  it("reads next step, attempts left and lock end", () => {
    expect(loginFailure(new ApiError(401, "authentication failed", { next_step: "voice", attempts_remaining: 2 })))
      .toEqual({ detail: "authentication failed", next_step: "voice", attempts_remaining: 2, locked_until: null });
    expect(loginFailure(new ApiError(401, "authentication failed", { next_step: "locked", attempts_remaining: 0, locked_until: 1700000000 })))
      .toMatchObject({ next_step: "locked", locked_until: 1700000000 });
  });

  it("returns null for bare or unknown refusals", () => {
    expect(loginFailure(new ApiError(401, "authentication failed"))).toBeNull();
    expect(loginFailure(new ApiError(401, "x", { next_step: "teleport" }))).toBeNull();
    expect(loginFailure(new Error("x"))).toBeNull();
    expect(isUnauthorized(new ApiError(401, "not authenticated"))).toBe(true);
    expect(isUnauthorized(new ApiError(403, "x"))).toBe(false);
  });
});

describe("api client", () => {
  const fetchMock = vi.fn<typeof fetch>();
  beforeEach(() => {
    resetHealthCache();
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("sends the CSRF header named by /health and JSON bodies", async () => {
    fetchMock.mockResolvedValueOnce(json(200, HEALTH)).mockResolvedValueOnce(json(200, { nonce: "n", digits: "1234", expires_at: 1, ttl_seconds: 60 }));
    const ch = await api.voiceStart("spk01");
    expect(ch.digits).toBe("1234");
    const [url, init] = fetchMock.mock.calls[1]!;
    expect(url).toBe("/auth/voice/start");
    expect(init?.method).toBe("POST");
    expect(new Headers(init?.headers).get("X-Voice-Access")).toBe("1");
    expect(init?.body).toBe(JSON.stringify({ login: "spk01" }));
    expect(init?.credentials).toBe("same-origin");
  });

  it("throws ApiError with the body of a refused login", async () => {
    fetchMock.mockResolvedValueOnce(json(200, HEALTH)).mockResolvedValueOnce(
      json(401, { detail: "authentication failed", next_step: "pin_required", attempts_remaining: 3 }));
    const err = await api.voiceVerify("n", new Blob(["x"], { type: "audio/webm" })).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(401);
    expect(loginFailure(err)).toMatchObject({ next_step: "pin_required", attempts_remaining: 3 });
    const [url, init] = fetchMock.mock.calls[1]!;
    expect(url).toBe("/auth/voice/verify?nonce=n");
    expect(new Headers(init?.headers).get("Content-Type")).toBe("audio/webm");
  });

  it("maps a network failure to status 0", async () => {
    fetchMock.mockResolvedValueOnce(json(200, HEALTH)).mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const err = await api.me().catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(0);
    expect(errorMessage(err)).toBe("Brak połączenia z serwerem.");
  });

  it("caches /health and drops empty query values", async () => {
    fetchMock.mockResolvedValueOnce(json(200, HEALTH))
      .mockImplementation(async () => json(200, { total: 0, limit: 50, offset: 0, items: [] }));
    await api.attempts({ kind: "voice", user_id: undefined, accepted: "", offset: 0 });
    await api.attempts({ kind: "pin" });
    expect(fetchMock.mock.calls.filter(([u]) => u === "/health")).toHaveLength(1);
    expect(fetchMock.mock.calls[1]![0]).toBe("/admin/attempts?kind=voice&offset=0");
  });

  it("stats without a chosen source leaves the default to the server", async () => {
    fetchMock.mockResolvedValueOnce(json(200, HEALTH)).mockImplementation(async () => json(200, {}));
    await api.stats(14, null);
    await api.stats(14, "operator");
    const [first, second] = fetchMock.mock.calls.slice(1).map(([u]) => new URL(String(u), "http://x").searchParams);
    expect(first!.has("daily_source")).toBe(false);
    expect(second!.get("daily_source")).toBe("operator");
  });
});

describe("enrollment quality", () => {
  it("says what to improve for every reason", () => {
    const err = new ApiError(422, "enrollment recording rejected", { detail: "enrollment recording rejected", reasons: ["noisy", "mixed_voices", "future_code"] });
    const msg = errorMessage(err);
    expect(msg).toMatch(/^Nagranie odrzucone\./);
    expect(msg).toContain("szum w tle");
    expect(msg).toContain("tylko jedna osoba");
    expect(msg).not.toContain("future_code");
  });

  it("ignores missing warnings", () => {
    expect(enrollHints(undefined)).toEqual([]);
    expect(enrollHints(["too_quiet"])).toHaveLength(1);
  });
});
