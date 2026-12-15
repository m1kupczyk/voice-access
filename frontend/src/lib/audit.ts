/** Audit old/new value as "key: value" pairs; nested objects use dotted keys, null -> none. */
export function keyValues(v: unknown, prefix = ""): [string, string][] {
  if (v === null || v === undefined) return [];
  if (Array.isArray(v)) return [[prefix, v.map((x) => (typeof x === "object" && x !== null ? JSON.stringify(x) : String(x))).join(", ")]];
  if (typeof v === "object") {
    return Object.entries(v as Record<string, unknown>).flatMap(([k, x]) => {
      const key = prefix ? `${prefix}.${k}` : k;
      return x === null || x === undefined ? [[key, "–"] as [string, string]] : keyValues(x, key);
    });
  }
  if (typeof v === "boolean") return [[prefix, v ? "tak" : "nie"]];
  return [[prefix, String(v)]];
}
