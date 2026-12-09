/** JSON wrappers around localStorage / sessionStorage that never throw. */
function make(getStore) {
  return {
    get(key, fallback = null) {
      try {
        const raw = getStore().getItem(key)
        return raw == null ? fallback : JSON.parse(raw)
      } catch {
        return fallback
      }
    },
    set(key, value) {
      try {
        if (value === undefined || value === null) getStore().removeItem(key)
        else getStore().setItem(key, JSON.stringify(value))
      } catch {
        /* storage full or unavailable */
      }
    },
    remove(key) {
      try {
        getStore().removeItem(key)
      } catch {
        /* ignore */
      }
    },
  }
}

export const storage = make(() => window.localStorage)
export const sessionStore = make(() => window.sessionStorage)

export const KEYS = {
  theme: 'pg.theme',
  lastAnalysis: 'pg.lastAnalysis',
  sidebarCollapsed: 'pg.sidebarCollapsed',
  uploadSession: 'pg.uploadSession',
  activeJob: 'pg.activeJob',
  chat: (analysisId) => `pg.chat.${analysisId}`,
}
