/** Shared Recharts styling: recessive grid/axes, text tokens for labels. */
export const axisProps = {
  stroke: 'var(--chart-grid)',
  tick: { fill: 'var(--chart-text)', fontSize: 11 },
  tickLine: false,
  axisLine: false,
}
export const gridProps = { stroke: 'var(--chart-grid)', strokeDasharray: '0', vertical: false }

export const tooltipProps = {
  cursor: { fill: 'var(--chart-grid)', opacity: 0.5 },
  contentStyle: {
    background: 'var(--chart-surface)',
    border: '1px solid var(--chart-grid)',
    borderRadius: 8,
    fontSize: 12,
    color: 'var(--chart-text)',
  },
  labelStyle: { color: 'var(--chart-text)', fontWeight: 600 },
  itemStyle: { color: 'var(--chart-text)' },
}
