import { describe, expect, it } from "vitest";
import { ApiError } from "@/lib/api";
import { REQUEST_STATUS_PL, REQUEST_STATUS_TONE, requestNote } from "@/lib/enrollRequests";
import { errorMessage } from "@/lib/errors";
import { count, WNIOSEK } from "@/lib/plural";

describe("enrollment requests", () => {
  it("translates server notes and keeps admin notes", () => {
    expect(requestNote("automatic: superseded by re-enrollment")).toMatch(/ponownie/);
    expect(requestNote("zgłoś się przy stanowisku")).toBe("zgłoś się przy stanowisku");
    expect(requestNote(null)).toBeNull();
    expect(requestNote("")).toBeNull();
  });

  it("labels every status with a tone", () => {
    expect(Object.keys(REQUEST_STATUS_PL).sort()).toEqual(Object.keys(REQUEST_STATUS_TONE).sort());
    expect(REQUEST_STATUS_TONE.approved).toBe("ok");
    expect(REQUEST_STATUS_TONE.rejected).toBe("fail");
  });

  it("maps request errors to Polish", () => {
    expect(errorMessage(new ApiError(403, "voice session required"))).toMatch(/zalogowaniu głosem/);
    expect(errorMessage(new ApiError(409, "a request is already pending"))).toMatch(/oczekujący wniosek/);
    expect(errorMessage(new ApiError(422, "note longer than 500 characters"))).toBe("Notatka może mieć najwyżej 500 znaków.");
    expect(count(2, WNIOSEK)).toBe("2 wnioski");
  });
});

describe("sample rejection", () => {
  it("shows users one generic message for every check", () => {
    expect(requestNote("automatic: sample not accepted")).toBe("Próbka nie została przyjęta.");
    expect(errorMessage(new ApiError(429, "too many requests today"))).toMatch(/limit wniosków/);
  });
});
