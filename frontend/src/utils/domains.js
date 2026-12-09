/**
 * Domain → chart color. Colour follows the domain (never its rank), in the
 * fixed order the backend defines DOMAINS. The reference palette validates
 * eight categorical slots, so the last two domains share the neutral "other"
 * colour and are always identified by name in legends and tooltips.
 */
const SLOTS = [1, 2, 3, 4, 5, 6, 7, 8]

export function domainColorVar(domain, domains = []) {
  const i = domains.indexOf(domain)
  if (i < 0 || i >= SLOTS.length) return 'var(--series-other)'
  return `var(--series-${SLOTS[i]})`
}

/** Resolve a CSS variable to a concrete colour (canvas drawing needs real values). */
export function resolveCssColor(value) {
  if (!value?.startsWith('var(')) return value
  const name = value.slice(4, -1)
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#9ca3af'
}
