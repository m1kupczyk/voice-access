import { describe, expect, it } from "vitest";
import { keyValues } from "@/lib/audit";
import { checksOfRow } from "@/lib/checks";
import { scenarioColor } from "@/lib/colors";
import { sourceLabel } from "@/lib/format";
import { shortenPath } from "@/lib/paths";
import { attemptsLeft, count, failedAttempts, GLOSOWA, PROBA, WPIS } from "@/lib/plural";

describe("Polish plurals (Intl.PluralRules)", () => {
  it("picks one / few / many", () => {
    expect([0, 1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 102, 112].map((n) => count(n, PROBA))).toEqual([
      "0 prób", "1 próba", "2 próby", "4 próby", "5 prób", "11 prób", "12 prób", "14 prób",
      "21 prób", "22 próby", "25 prób", "102 próby", "112 prób",
    ]);
    expect(count(3, WPIS)).toBe("3 wpisy");
  });
  it("agrees the verb", () => {
    expect(attemptsLeft(1, GLOSOWA)).toBe("Pozostała 1 próba głosowa");
    expect(attemptsLeft(2, GLOSOWA)).toBe("Pozostały 2 próby głosowe");
    expect(attemptsLeft(0, GLOSOWA)).toBe("Pozostało 0 prób głosowych");
    expect(attemptsLeft(5)).toBe("Pozostało 5 prób");
    expect(failedAttempts(1)).toBe("była 1 nieudana próba");
    expect(failedAttempts(3)).toBe("były 3 nieudane próby");
    expect(failedAttempts(7)).toBe("było 7 nieudanych prób");
  });
});

describe("shortenPath", () => {
  it("keeps short paths and the file name", () => {
    expect(shortenPath("results/a.json", 40)).toBe("results/a.json");
    const p = "results/replay/own_spk01_ctrl_hp_noc0_seed1234/metrics.json";
    const s = shortenPath(p, 44);
    expect(s.length).toBeLessThanOrEqual(44);
    expect(s.startsWith("results/…/")).toBe(true);
    expect(s.endsWith("metrics.json")).toBe(true);
  });
  it("falls back to a character ellipsis", () => {
    const s = shortenPath("x".repeat(100), 20);
    expect(s.length).toBe(20);
    expect(s).toContain("…");
  });
});

describe("audit key: value", () => {
  it("flattens nested objects with dotted keys", () => {
    expect(keyValues({ name: "spk01", deleted: { attempts: 3, sessions: 1 }, pin_set: true, x: null })).toEqual([
      ["name", "spk01"], ["deleted.attempts", "3"], ["deleted.sessions", "1"], ["pin_set", "tak"], ["x", "–"],
    ]);
    expect(keyValues(5)).toEqual([["", "5"]]);
    expect(keyValues(null)).toEqual([]);
  });
});

describe("checks and labels", () => {
  const row = { digits_ok: 1, score_ok: 0, cm_ok: 1, cm_score: 0.4, reject_reason: "speaker" };
  it("maps stored columns to three checks", () => {
    expect(checksOfRow(row)).toEqual({ speaker: false, digits: true, cm: true, expired: false });
    expect(checksOfRow({ ...row, cm_score: null }).cm).toBeNull(); // CM disabled
    expect(checksOfRow({ digits_ok: null, score_ok: null, cm_ok: null, cm_score: null, reject_reason: "expired" }).expired).toBe(true);
  });
  it("labels pre-migration voice rows and keeps fixed scenario colours", () => {
    expect(sourceLabel("voice", null)).toBe("Sprzed migracji");
    expect(sourceLabel("pin", "login")).toBe("Logowanie");
    expect(scenarioColor("genuine")).toBe("var(--series-1)");
    expect(scenarioColor("genuine")).not.toBe(scenarioColor("replay"));
  });
});
