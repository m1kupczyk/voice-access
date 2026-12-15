/**
 * Shortens a long path in the middle, keeping the first segment and as many trailing segments as
 * fit ("results/…/own_spk01_seed1234/metrics.json"); falls back to a character ellipsis.
 */
export function shortenPath(path: string, max: number): string {
  if (path.length <= max) return path;
  const parts = path.split("/");
  const head = parts[0] ?? "";
  let tail = parts[parts.length - 1] ?? "";
  if (parts.length > 2 && head.length + tail.length + 3 <= max) {
    for (let i = parts.length - 2; i > 0; i--) {
      const next = `${parts[i]}/${tail}`;
      if (head.length + next.length + 3 > max) break;
      tail = next;
    }
    return `${head}/…/${tail}`;
  }
  const keep = Math.max(1, max - 1);
  const front = Math.ceil(keep / 2);
  return `${path.slice(0, front)}…${path.slice(path.length - (keep - front))}`;
}
