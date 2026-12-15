import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "@/lib/api";
import { errorMessage } from "@/lib/errors";
import { fmtBytes } from "@/lib/format";

describe("fmtBytes", () => {
  it("uses binary steps and a decimal comma", () => {
    expect(fmtBytes(0)).toBe("0 B");
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtBytes(1536)).toBe("1,5 KB");
    expect(fmtBytes(2 * 1024 * 1024)).toBe("2,0 MB");
  });
});

describe("protected files", () => {
  const fetchMock = vi.fn<typeof fetch>();
  beforeEach(() => {
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it("downloads by id and returns the body", async () => {
    fetchMock.mockResolvedValueOnce(new Response("abc", { status: 200, headers: { "content-type": "text/plain" } }));
    const blob = await api.downloadFile("ab/../cd");
    expect(await blob.text()).toBe("abc");
    expect(fetchMock.mock.calls[0]![0]).toBe("/files/ab%2F..%2Fcd");
  });

  it("maps a PIN-session refusal to the voice-verification message", async () => {
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "voice session required" }), { status: 403, headers: { "content-type": "application/json" } }));
    const err = await api.downloadFile("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(errorMessage(err)).toMatch(/Wymagana weryfikacja głosowa/);
    expect(errorMessage(new ApiError(404, "file not found"))).toBe("Nie znaleziono pliku.");
  });
});
