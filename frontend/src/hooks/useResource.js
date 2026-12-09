import { useCallback, useEffect, useSyncExternalStore } from 'react'

/**
 * Tiny request cache (replaces st.cache_data for the frontend).
 * Each key holds { data, error, promise }. Results stay cached across page
 * navigation, so switching pages never re-runs or re-downloads an analysis.
 */
const cache = new Map()
const listeners = new Set()
const emit = () => listeners.forEach((l) => l())

export function setCached(key, data) {
  cache.set(key, { data, error: null, promise: null })
  emit()
}

export function invalidate(prefix) {
  for (const key of cache.keys()) if (key.startsWith(prefix)) cache.delete(key)
  emit()
}

function load(key, fetcher) {
  const entry = cache.get(key)
  if (entry?.promise || entry?.data !== undefined) return
  const promise = fetcher()
    .then((data) => cache.set(key, { data, error: null, promise: null }))
    .catch((error) => cache.set(key, { data: undefined, error, promise: null }))
    .finally(emit)
  cache.set(key, { data: undefined, error: null, promise })
  emit()
}

export function useResource(key, fetcher) {
  const subscribe = useCallback((cb) => {
    listeners.add(cb)
    return () => listeners.delete(cb)
  }, [])
  const entry = useSyncExternalStore(subscribe, () => (key ? cache.get(key) : undefined))

  useEffect(() => {
    if (key) load(key, fetcher)
    // fetcher is intentionally not a dependency: the key identifies the request
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  const reload = useCallback(() => {
    if (!key) return
    cache.delete(key)
    load(key, fetcher)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  return {
    data: entry?.data,
    error: entry?.error ?? null,
    loading: Boolean(key) && (!entry || Boolean(entry.promise)),
    reload,
  }
}
