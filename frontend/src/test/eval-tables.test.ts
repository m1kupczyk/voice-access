import { describe, expect, it } from "vitest";
import { DIRECTION_COLOR, directionTrack } from "@/lib/colors";
import {
  cellAt, cellView, chartValue, controlCount, directionMeta, distinctShortPaths, errorOffsets,
  intervalMarks, visibleColumns, visibleRows,
} from "@/lib/evalTables";
import type { EvalCell, EvalTable } from "@/lib/types";

const rate = (over: Partial<EvalCell> = {}): EvalCell => ({
  text: "29/30; 96,67 [82,78; 99,92]", kind: "rate", main: "96,67", unit: "%", sub: "29/30",
  interval: "[82,78; 99,92]", interval_kind: "ci",
  raw: { k: 29, n: 30, rate: 96.6667, ci_lo: 82.78, ci_hi: 99.92, unit: "%" },
  direction: "higher_better", measure: "accept", source: "results/x/metrics.json", key: "a.b", ...over,
});
const text = (s: string): EvalCell => ({
  text: s, kind: "text", main: s, unit: "", sub: null, interval: null, interval_kind: null, raw: null,
  direction: "neutral", measure: null, source: null, key: null,
});

describe("cell formatting", () => {
  it("shows the stored pieces as written, never re-formatted", () => {
    expect(cellView(rate())).toEqual({ main: "96,67", unit: "%", sub: "29/30", interval: "[82,78; 99,92]", intervalKind: "ci", isValue: true });
    const v = cellView(rate({ main: "0,00", sub: "0/100", interval: "[0,00; 3,62]", raw: { k: 0, n: 100, rate: 0, ci_lo: 0, ci_hi: 3.62, unit: "%" } }));
    expect([v.main, v.sub, v.interval]).toEqual(["0,00", "0/100", "[0,00; 3,62]"]);
  });
  it("treats text and count cells as plain text", () => {
    expect(cellView(text("GMM-UBM")).isValue).toBe(false);
    expect(cellView({ ...text("37611"), kind: "count" }).isValue).toBe(false);
    expect(cellView({ ...text("11/11"), kind: "kn", direction: "higher_better" }).isValue).toBe(true);
  });
  it("places interval and value on the 0–100 % scale from raw values", () => {
    expect(intervalMarks(rate())).toEqual({ lo: 82.78, hi: 99.92, value: 96.6667, kind: "ci" });
    const range = rate({ kind: "number", interval_kind: "range", raw: { value: 1.08, min: 0, max: 6.45, unit: "%" } });
    expect(intervalMarks(range)).toEqual({ lo: 0, hi: 6.45, value: 1.08, kind: "range" });
    expect(intervalMarks(rate({ raw: { value: 0.11, unit: "" }, interval_kind: null }))).toBeNull();
    expect(intervalMarks(text("x"))).toBeNull();
  });
  it("gives chart values and error-bar offsets from raw values", () => {
    expect(chartValue(rate())).toBe(96.6667);
    const [lo, hi] = errorOffsets(rate()) ?? [NaN, NaN];
    expect(lo).toBeCloseTo(13.8867, 4);
    expect(hi).toBeCloseTo(3.2533, 4);
    expect(errorOffsets(text("x"))).toBeNull();
  });
});

describe("colour and label by direction", () => {
  it("arrow and label: higher / lower is better, none for neutral", () => {
    expect(directionMeta("higher_better", "pl")).toEqual({ arrow: "up", label: "wyżej = lepiej" });
    expect(directionMeta("lower_better", "pl")).toEqual({ arrow: "down", label: "niżej = lepiej" });
    expect(directionMeta("lower_better", "en")).toEqual({ arrow: "down", label: "lower is better" });
    expect(directionMeta("neutral", "pl")).toEqual({ arrow: null, label: null });
  });
  it("track runs from the bad colour to the good colour in the better direction", () => {
    const up = directionTrack("higher_better");
    const down = directionTrack("lower_better");
    expect(up.indexOf(DIRECTION_COLOR.bad)).toBeLessThan(up.indexOf(DIRECTION_COLOR.good));
    expect(down.indexOf(DIRECTION_COLOR.good)).toBeLessThan(down.indexOf(DIRECTION_COLOR.bad));
    expect(directionTrack("neutral")).toBe("var(--muted)");
  });
});

describe("table helpers", () => {
  const t: EvalTable = {
    key: "T4", caption: "", header: ["Wariant", "EER", "PU"], align: "lrr", sources: [], ci_method: "", notes: [],
    rows: [["a", "1", "x"], ["b", "2", "y"], ["c", "3", "z"]],
    columns: [
      { id: "variant", label: "Wariant", direction: null, measure: null, merged_into: null },
      { id: "eer", label: "EER", direction: "lower_better", measure: "eer", merged_into: null },
      { id: "eer_ci", label: "PU", direction: null, measure: null, merged_into: "eer" },
    ],
    row_meta: [
      { id: "a", direction: null, measure: null, group: "primary" },
      { id: "b", direction: null, measure: null, group: "control" },
      { id: "c", direction: null, measure: null, group: "control" },
    ],
    cells: [[text("a"), rate(), text("x")], [text("b"), rate({ main: "2" }), text("y")], [text("c"), rate(), text("z")]],
  };
  it("hides merged columns and control rows by default", () => {
    expect(visibleColumns(t).map((c) => c.col.id)).toEqual(["variant", "eer"]);
    expect(visibleRows(t, false)).toEqual([0]);
    expect(visibleRows(t, true)).toEqual([0, 1, 2]);
    expect(controlCount(t)).toBe(2);
  });
  it("resolves cell references by row and column id", () => {
    expect(cellAt(t, { row: "b", col: "eer" })?.main).toBe("2");
    expect(cellAt(t, { row: "nope", col: "eer" })).toBeNull();
  });
});

describe("distinctShortPaths", () => {
  it("keeps the run directory and makes labels unique", () => {
    const m = distinctShortPaths([
      "results/replay/own_spk01_primary_seed1234/metrics.json",
      "results/replay/own_spk01_ctrl_hp_noc0_seed1234/metrics.json",
      "results/live/test2/stats.json",
      "results/live/test2/excl33/stats.json",
      "results/a/run/metrics.json",
      "results/b/run/metrics.json",
    ]);
    expect(m.get("results/replay/own_spk01_primary_seed1234/metrics.json")).toBe("…/own_spk01_primary_seed1234/metrics.json");
    expect(m.get("results/live/test2/excl33/stats.json")).toBe("…/excl33/stats.json");
    expect(m.get("results/a/run/metrics.json")).toBe("…/a/run/metrics.json");
    expect(new Set(m.values()).size).toBe(6);
  });
});
