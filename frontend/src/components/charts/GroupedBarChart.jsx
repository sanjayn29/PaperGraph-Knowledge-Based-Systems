import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axisProps, gridProps, tooltipProps } from './chartTheme'
import { ChartFrame } from './ChartFrame'

/**
 * Grouped bars: categories on the x-axis, one bar per series. Series colours are
 * assigned in fixed slot order by series identity (passed in), never by rank.
 */
export function GroupedBarChart({ title, description, data, xKey, series, height = 300, valueFormat = (v) => v }) {
  return (
    <ChartFrame
      title={title}
      description={description}
      height={height}
      columns={[{ key: xKey, label: 'Metric' }, ...series.map((s) => ({ key: s.key, label: s.label, format: (v) => (v == null ? '–' : valueFormat(v)) }))]}
      rows={data}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: -8 }} barGap={2}>
          <CartesianGrid {...gridProps} />
          <XAxis dataKey={xKey} {...axisProps} />
          <YAxis {...axisProps} domain={[0, 1]} tickFormatter={valueFormat} />
          <Tooltip {...tooltipProps} formatter={(v, name) => [v == null ? '–' : valueFormat(v), name]} />
          <Legend wrapperStyle={{ fontSize: 12, color: 'var(--chart-text)' }} iconType="circle" iconSize={8} />
          {series.map((s) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={[4, 4, 0, 0]} maxBarSize={22} isAnimationActive={false} />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  )
}
