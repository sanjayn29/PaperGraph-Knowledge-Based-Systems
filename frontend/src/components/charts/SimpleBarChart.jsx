import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { axisProps, gridProps, tooltipProps } from './chartTheme'
import { ChartFrame } from './ChartFrame'

/**
 * Single-series bar chart (magnitude). One hue, thin bars with rounded data ends,
 * hover tooltip, and a table view. `layout="horizontal-bars"` suits long labels.
 */
export function SimpleBarChart({
  title,
  description,
  data,
  xKey,
  yKey,
  xLabel,
  yLabel,
  horizontal = false,
  height,
  valueFormat = (v) => v,
  color = 'var(--series-1)',
}) {
  const h = height ?? (horizontal ? Math.max(180, data.length * 28 + 40) : 260)
  const truncate = (s) => (String(s).length > 28 ? `${String(s).slice(0, 26)}…` : s)
  return (
    <ChartFrame
      title={title}
      description={description}
      height={h}
      columns={[
        { key: xKey, label: xLabel },
        { key: yKey, label: yLabel, format: valueFormat },
      ]}
      rows={data}
    >
      <ResponsiveContainer width="100%" height="100%">
        {horizontal ? (
          <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }} barCategoryGap={6}>
            <CartesianGrid {...gridProps} horizontal={false} vertical />
            <XAxis type="number" {...axisProps} tickFormatter={valueFormat} />
            <YAxis type="category" dataKey={xKey} width={170} {...axisProps} tickFormatter={truncate} interval={0} />
            <Tooltip {...tooltipProps} formatter={(v) => [valueFormat(v), yLabel]} />
            <Bar dataKey={yKey} fill={color} radius={[0, 4, 4, 0]} maxBarSize={18} isAnimationActive={false} />
          </BarChart>
        ) : (
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: -8 }}>
            <CartesianGrid {...gridProps} />
            <XAxis dataKey={xKey} {...axisProps} />
            <YAxis {...axisProps} tickFormatter={valueFormat} />
            <Tooltip {...tooltipProps} formatter={(v) => [valueFormat(v), yLabel]} />
            <Bar dataKey={yKey} fill={color} radius={[4, 4, 0, 0]} maxBarSize={40} isAnimationActive={false} />
          </BarChart>
        )}
      </ResponsiveContainer>
    </ChartFrame>
  )
}
