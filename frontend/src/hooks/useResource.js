import { useCallback, useEffect, useSyncExternalStore } from 'react'

/**
 * Tiny request cache (replaces st.cache_data for the frontend).
 * Each key holds { data, error, promise }. Successful results stay cached
 * across page navigation; failed requests are NOT kept, so the next mount (or
 * reload()) retries. The cache is bounded (least-recently-used eviction).
 */
export const MAX_CACHE_ENTRIES = 60
const cache = new Map()
const listeners = new Set()
const emit = () => listeners.forEach((l) => l())

function touch(key, entry) {
  cache.delete(key)
  cache.set(key, entry)
  while (cache.size > MAX_CACHE_ENTRIES) {
    const oldest = cache.keys().next().value
    if (cache.get(oldest)?.promise) break // never evict an in-flight request
    cache.delete(oldest)
  }
}

export function setCached(key, data) {
  touch(key, { data, error: null, promise: null, failed: false })
  emit()
}

export function invalidate(prefix) {
  for (const key of [...cache.keys()]) if (key.startsWith(prefix)) cache.delete(key)
  emit()
}

export function cacheSize() {
  return cache.size
}

function load(key, fetcher, force = false) {
  const entry = cache.get(key)
  if (entry?.promise) return
  if (!force && entry?.data !== undefined) {
    touch(key, entry)
    return
  }
  if (!force && entry?.failed) return // shown until the user retries or remounts
  const promise = fetcher()
    .then((data) => touch(key, { data, error: null, promise: null, failed: false }))
    .catch((error) => touch(key, { data: undefined, error, promise: null, failed: true }))
    .finally(emit)
  touch(key, { data: undefined, error: null, promise, failed: false })
  emit()
}

export function useResource(key, fetcher) {
  const subscribe = useCallback((cb) => {
    listeners.add(cb)
    return () => listeners.delete(cb)
  }, [])
  const entry = useSyncExternalStore(subscribe, () => (key ? cache.get(key) : undefined))

  useEffect(() => {
    if (!key) return
    // A failed entry from an earlier visit is retried on mount.
    const previous = cache.get(key)
    load(key, fetcher, Boolean(previous?.failed))
    // fetcher is intentionally not a dependency: the key identifies the request
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  const reload = useCallback(() => {
    if (key) load(key, fetcher, true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  return {
    data: entry?.data,
    error: entry?.error ?? null,
    loading: Boolean(key) && (!entry || Boolean(entry.promise)),
    reload,
  }
}
