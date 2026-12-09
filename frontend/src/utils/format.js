export const fmt = (value, digits = 3) =>
  value === null || value === undefined || Number.isNaN(Number(value)) ? 'N/A' : Number(value).toFixed(digits)

export const pct = (value) => `${Math.round(Number(value || 0) * 100)}%`

export function formatDate(iso) {
  if (!iso) return 'N/A'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 19).replace('T', ' ')
  return d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function formatBytes(bytes) {
  if (!bytes) return '0 KB'
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export const humanize = (s) =>
  String(s || '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())

/** Strip leading emoji/pictographs that the pipeline puts in progress messages. */
export const stripEmoji = (s) => String(s || '').replace(/^[^\p{L}\p{N}]+/u, '').trim()
