import { Table2, BarChart3 } from 'lucide-react'
import { useState } from 'react'
import { Card, CardHeader } from '../common'

/**
 * Card wrapper for every chart: a title, the chart, and a table view toggle
 * so values are never conveyed by the graphic alone.
 */
export function ChartFrame({ title, description, columns, rows, height = 260, children }) {
  const [table, setTable] = useState(false)
  return (
    <Card>
      <CardHeader
        title={title}
        description={description}
        actions={
          <button
            onClick={() => setTable((t) => !t)}
            className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-gray-500 hover:bg-gray-100 dark:text-gray-400 dark:hover:bg-gray-800"
            aria-pressed={table}
          >
            {table ? <BarChart3 className="h-3.5 w-3.5" /> : <Table2 className="h-3.5 w-3.5" />}
            {table ? 'Chart' : 'Table'}
          </button>
        }
      />
      <div className="p-4">
        {table ? (
          <div className="max-h-[320px] overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-white dark:bg-gray-900">
                <tr>
                  {columns.map((c) => (
                    <th key={c.key} className="border-b border-gray-200 px-2 py-1.5 font-medium text-gray-500 dark:border-gray-800">
                      {c.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i} className="border-b border-gray-100 dark:border-gray-800/60">
                    {columns.map((c) => (
                      <td key={c.key} className="px-2 py-1.5 tabular-nums text-gray-700 dark:text-gray-300">
                        {c.format ? c.format(r[c.key]) : r[c.key]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ height }}>{children}</div>
        )}
      </div>
    </Card>
  )
}
