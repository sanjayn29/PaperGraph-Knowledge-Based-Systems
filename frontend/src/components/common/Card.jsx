import { cn } from '../../utils/cn'

export function Card({ className, children, ...props }) {
  return (
    <section className={cn('card', className)} {...props}>
      {children}
    </section>
  )
}

export function CardHeader({ title, description, icon: Icon, actions, className }) {
  return (
    <div className={cn('flex flex-wrap items-start justify-between gap-3 border-b border-gray-100 px-5 py-4 dark:border-gray-800', className)}>
      <div className="min-w-0">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-gray-900 dark:text-gray-100">
          {Icon && <Icon className="h-4 w-4 text-brand-600 dark:text-brand-300" aria-hidden />}
          {title}
        </h2>
        {description && <p className="mt-0.5 text-xs text-gray-500 dark:text-gray-400">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  )
}

export const CardBody = ({ className, children }) => <div className={cn('p-5', className)}>{children}</div>
