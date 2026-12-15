// Shared Recharts styling: recessive axes and grid, popover-coloured tooltip.

export const AXIS = { stroke: "var(--color-muted-foreground)", fontSize: 12, tickLine: false, axisLine: false } as const;
export const GRID = { stroke: "var(--color-border)", strokeDasharray: "3 3", vertical: false } as const;
export const TOOLTIP = {
  contentStyle: { background: "var(--color-popover)", border: "1px solid var(--color-border)", borderRadius: 8, color: "var(--color-popover-foreground)", fontSize: 12 },
  labelStyle: { color: "var(--color-popover-foreground)", fontWeight: 600 },
  itemStyle: { color: "var(--color-popover-foreground)" },
  cursor: { fill: "var(--color-muted)", opacity: 0.6 },
  itemSorter: () => 0, // keep series order (stable sort), not alphabetical
} as const;
export const LEGEND = { wrapperStyle: { fontSize: 12, color: "var(--color-muted-foreground)" }, iconType: "square" as const, iconSize: 10, itemSorter: null };
