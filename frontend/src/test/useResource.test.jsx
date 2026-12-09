import { render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { invalidate, useResource } from '../hooks/useResource'

function Probe({ k, fetcher }) {
  const { data, loading } = useResource(k, fetcher)
  return <div>{loading ? 'loading' : data}</div>
}

describe('useResource cache', () => {
  it('fetches once and reuses cached data across remounts (page switches)', async () => {
    const fetcher = vi.fn().mockResolvedValue('result')
    const first = render(<Probe k="t:1" fetcher={fetcher} />)
    await screen.findByText('result')
    first.unmount()
    render(<Probe k="t:1" fetcher={fetcher} />)
    expect(screen.getByText('result')).toBeInTheDocument()
    expect(fetcher).toHaveBeenCalledTimes(1)
    invalidate('t:')
  })
  it('keeps separate entries per key', async () => {
    const a = vi.fn().mockResolvedValue('A')
    const b = vi.fn().mockResolvedValue('B')
    render(
      <>
        <Probe k="k:a" fetcher={a} />
        <Probe k="k:b" fetcher={b} />
      </>,
    )
    await waitFor(() => expect(screen.getByText('A')).toBeInTheDocument())
    expect(screen.getByText('B')).toBeInTheDocument()
    invalidate('k:')
  })
})
