import { Menu, Moon, Sun } from 'lucide-react'
import { Suspense, useEffect, useState } from 'react'
import { Outlet, useLocation, useMatch } from 'react-router-dom'
import { PageSkeleton } from '../components/common'
import { ErrorBoundary } from '../components/common/ErrorBoundary'
import { Sidebar } from '../components/layout/Sidebar'
import { useTheme } from '../context/ThemeContext'
import { useLocalStorage } from '../hooks/useLocalStorage'
import { cn } from '../utils/cn'
import { KEYS, storage } from '../utils/storage'

export function AppLayout() {
  const { theme, toggle } = useTheme()
  const [collapsed, setCollapsed] = useLocalStorage(KEYS.sidebarCollapsed, false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const match = useMatch('/analysis/:analysisId/*')
  const location = useLocation()
  // AnalysisLayout records the last successfully opened analysis in localStorage.
  const analysisId = match?.params.analysisId || storage.get(KEYS.lastAnalysis, null)

  useEffect(() => setMobileOpen(false), [location.pathname])

  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>

      {/* Desktop sidebar */}
      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-30 hidden border-r border-gray-200 bg-white transition-[width] duration-200 lg:block dark:border-gray-800 dark:bg-gray-900',
          collapsed ? 'w-16' : 'w-64',
        )}
      >
        <Sidebar collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} analysisId={analysisId} />
      </aside>

      {/* Mobile sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-gray-950/40" onClick={() => setMobileOpen(false)} aria-hidden />
          <aside className="relative h-full w-72 animate-slide-up bg-white dark:bg-gray-900">
            <Sidebar analysisId={analysisId} mobile onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}

      <div className={cn('transition-[padding] duration-200', collapsed ? 'lg:pl-16' : 'lg:pl-64')}>
        <header className="sticky top-0 z-20 flex h-14 items-center gap-3 border-b border-gray-200 bg-white/80 px-4 backdrop-blur sm:px-6 dark:border-gray-800 dark:bg-gray-950/80">
          <button
            className="rounded-lg p-1.5 text-gray-600 hover:bg-gray-100 lg:hidden dark:text-gray-300 dark:hover:bg-gray-800"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="flex-1" />
          <button
            onClick={toggle}
            className="rounded-lg p-2 text-gray-600 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-800"
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </header>
        <main id="main" className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          <ErrorBoundary resetKey={location.pathname}>
            <Suspense fallback={<PageSkeleton />}>
              <Outlet />
            </Suspense>
          </ErrorBoundary>
        </main>
      </div>
    </div>
  )
}
