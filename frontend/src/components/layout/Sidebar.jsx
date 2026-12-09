import { History, Info, LayoutDashboard, PanelLeftClose, PanelLeftOpen, Upload } from 'lucide-react'
import { NavLink } from 'react-router-dom'
import { cn } from '../../utils/cn'
import { ANALYSIS_SECTIONS } from '../../utils/sections'
import { StatusBadges } from './StatusBadges'

const MAIN_NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/upload', label: 'New Analysis', icon: Upload },
  { to: '/history', label: 'History', icon: History },
  { to: '/about', label: 'About', icon: Info },
]

function NavItem({ to, label, icon: Icon, end, collapsed, onNavigate }) {
  return (
    <NavLink
      to={to}
      end={end}
      onClick={onNavigate}
      title={collapsed ? label : undefined}
      className={({ isActive }) =>
        cn(
          'flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors',
          collapsed && 'justify-center',
          isActive
            ? 'bg-brand-50 font-medium text-brand-700 dark:bg-brand-900/30 dark:text-brand-200'
            : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900 dark:text-gray-400 dark:hover:bg-gray-800 dark:hover:text-gray-100',
        )
      }
    >
      <Icon className="h-4 w-4 shrink-0" aria-hidden />
      {collapsed ? <span className="sr-only">{label}</span> : <span className="truncate">{label}</span>}
    </NavLink>
  )
}

export function Sidebar({ collapsed, onToggle, analysisId, onNavigate, mobile }) {
  return (
    <div className="flex h-full flex-col">
      <div className={cn('flex h-14 items-center gap-2 px-4', collapsed && 'justify-center px-2')}>
        <img src="/favicon.svg" alt="" className="h-7 w-7" />
        {!collapsed && (
          <div className="leading-tight">
            <div className="text-sm font-semibold text-gray-900 dark:text-gray-50">PaperGraph</div>
            <div className="text-[11px] text-gray-500 dark:text-gray-400">AI Research Discovery</div>
          </div>
        )}
      </div>

      <nav className="flex-1 space-y-6 overflow-y-auto px-3 py-3" aria-label="Main navigation">
        <div className="space-y-0.5">
          {MAIN_NAV.map((item) => (
            <NavItem key={item.to} {...item} collapsed={collapsed} onNavigate={onNavigate} />
          ))}
        </div>

        {analysisId && (
          <div>
            {!collapsed && (
              <div className="label mb-1.5 px-2.5" title={analysisId}>
                Current analysis
              </div>
            )}
            <div className="space-y-0.5">
              {ANALYSIS_SECTIONS.map((s) => (
                <NavItem
                  key={s.path}
                  to={`/analysis/${analysisId}/${s.path}`}
                  label={s.label}
                  icon={s.icon}
                  collapsed={collapsed}
                  onNavigate={onNavigate}
                />
              ))}
            </div>
          </div>
        )}
      </nav>

      <div className="space-y-3 border-t border-gray-200 px-4 py-4 dark:border-gray-800">
        <StatusBadges collapsed={collapsed} />
        {!collapsed && (
          <p className="text-[11px] leading-snug text-gray-400 dark:text-gray-500">
            Results are exploratory candidate directions, not validated findings.
          </p>
        )}
        {!mobile && (
          <button
            onClick={onToggle}
            className={cn(
              'flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-gray-500 hover:bg-gray-100 dark:text-gray-400 dark:hover:bg-gray-800',
              collapsed && 'justify-center',
            )}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
            {!collapsed && 'Collapse'}
          </button>
        )}
      </div>
    </div>
  )
}
