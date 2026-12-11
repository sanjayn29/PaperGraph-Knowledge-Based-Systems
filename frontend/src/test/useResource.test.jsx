import { render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { MAX_CACHE_ENTRIES, cacheSize, invalidate, setCached, useResource } from '../hooks/useResource'

function Probe({ k, fetcher }) {
  const { data, loading, error } = useResource(k, fetcher)
  return <div>{loading ? 'loading' : error ? 'error' : data}</div>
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

  it('does not keep failures: a remount retries the request', async () => {
    const fetcher = vi.fn().mockRejectedValueOnce(new Error('offline')).mockResolvedValue('recovered')
    const first = render(<Probe k="e:1" fetcher={fetcher} />)
    await screen.findByText('error')
    first.unmount()
    render(<Probe k="e:1" fetcher={fetcher} />)
    await screen.findByText('recovered')
    expect(fetcher).toHaveBeenCalledTimes(2)
    invalidate('e:')
  })

  it('bounds the cache size (least recently used entries are evicted)', () => {
    invalidate('')
    for (let i = 0; i < MAX_CACHE_ENTRIES + 15; i += 1) setCached(`lru:${i}`, i)
    expect(cacheSize()).toBe(MAX_CACHE_ENTRIES)
    invalidate('')
  })
})
