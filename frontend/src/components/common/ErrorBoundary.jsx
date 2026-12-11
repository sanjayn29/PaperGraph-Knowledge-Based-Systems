import { Component } from 'react'
import { AlertTriangle, RotateCcw } from 'lucide-react'

/**
 * Catches render errors in a page so one broken section does not blank the
 * whole app. "Try again" re-mounts the children; navigation resets it too
 * (pass the route as `resetKey`).
 */
export class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error('Page render error', error, info?.componentStack)
  }

  componentDidUpdate(prevProps) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null })
    }
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div role="alert" className="mx-auto my-10 max-w-xl rounded-xl border border-red-200 bg-red-50 p-6 text-sm dark:border-red-900/60 dark:bg-red-950/30">
        <div className="flex items-center gap-2 font-semibold text-red-700 dark:text-red-300">
          <AlertTriangle className="h-4 w-4" aria-hidden="true" />
          This section could not be displayed
        </div>
        <p className="mt-2 text-red-700/90 dark:text-red-300/90">
          {String(this.state.error?.message || this.state.error)}
        </p>
        <button
          type="button"
          onClick={() => this.setState({ error: null })}
          className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-red-300 px-3 py-1.5 font-medium text-red-700 hover:bg-red-100 dark:border-red-800 dark:text-red-300 dark:hover:bg-red-900/40"
        >
          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Try again
        </button>
      </div>
    )
  }
}
