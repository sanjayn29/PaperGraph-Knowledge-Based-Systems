import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { invalidate } from '../hooks/useResource'
import Upload from '../pages/Upload'
import { config } from './fixtures'
import { renderPage } from './renderWithProviders'

vi.mock('../services/api', async (orig) => {
  const real = await orig()
  return {
    ...real,
    api: {
      config: vi.fn(),
      uploadPapers: vi.fn(),
      updateYears: vi.fn(),
      startAnalysis: vi.fn(),
      jobStatus: vi.fn(),
      getSession: vi.fn(),
      removeFile: vi.fn(),
      discardSession: vi.fn(),
    },
  }
})
const { api } = await import('../services/api')

const sessionWith = (n) => ({
  session_id: 's'.repeat(32),
  file_count: n,
  total_size: n * 1000,
  ready: n >= 5 && n <= 10,
  job_id: null,
  rejected: [],
  files: Array.from({ length: n }, (_, i) => ({
    file_id: `f${i}`,
    filename: `paper${i}.pdf`,
    size: 1000,
    detected_year: i === 0 ? null : 2020 + i,
    year_source: i === 0 ? 'estimated' : 'citation_header',
    year: i === 0 ? null : 2020 + i,
    looks_like_research: i !== 2,
    preview: { title: `Paper ${i}`, authors: [], abstract: '' },
  })),
})

const pdf = (name) => new File(['%PDF-1.4'], name, { type: 'application/pdf' })

beforeEach(() => {
  invalidate('')
  vi.clearAllMocks()
  api.config.mockResolvedValue(config)
})

describe('Upload workflow', () => {
  it('starts without inventing a year for files whose year is unknown', async () => {
    api.uploadPapers.mockResolvedValue(sessionWith(5))
    api.startAnalysis.mockResolvedValue({ job_id: 'job2', status: 'queued', step: 0, total: 9, progress: 0, message: 'Queued' })
    const user = userEvent.setup()
    renderPage(<Upload />)
    await user.upload(document.getElementById('pdf-input'), ['a', 'b', 'c', 'd', 'e'].map((n) => pdf(`${n}.pdf`)))
    await screen.findByLabelText('Year', { selector: '#year-f0' })
    await user.click(screen.getByRole('button', { name: /Run analysis/ }))
    await waitFor(() => expect(api.startAnalysis).toHaveBeenCalled())
    expect(api.updateYears).not.toHaveBeenCalled()
  })

  it('keeps polling through a transient network error', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      sessionStorage.setItem('pg.activeJob', '"jobX"')
      const running = { job_id: 'jobX', status: 'running', step: 3, total: 9, progress: 33, message: 'Working' }
      api.jobStatus
        .mockResolvedValueOnce(running) // restore on mount
        .mockRejectedValueOnce(Object.assign(new Error('Network Error'), { request: {} }))
        .mockResolvedValue({ ...running, step: 4, message: 'Still working' })
      renderPage(<Upload />)
      expect(await screen.findByText(/Working/)).toBeInTheDocument()
      await vi.advanceTimersByTimeAsync(1100)
      expect(await screen.findByText(/retrying \(1\/10\)/)).toBeInTheDocument()
      await vi.advanceTimersByTimeAsync(1100)
      expect(await screen.findByText(/Still working/)).toBeInTheDocument()
      expect(sessionStorage.getItem('pg.activeJob')).toBe('"jobX"')
    } finally {
      vi.useRealTimers()
      sessionStorage.clear()
    }
  })

  it('rejects non-PDF files on the client', async () => {
    const user = userEvent.setup({ applyAccept: false })
    renderPage(<Upload />)
    await user.upload(screen.getByLabelText('Select PDF files'), [
      new File(['x'], 'notes.txt', { type: 'text/plain' }),
    ])
    expect(await screen.findByText(/Only PDF files are accepted/)).toBeInTheDocument()
    expect(api.uploadPapers).not.toHaveBeenCalled()
  })

  it('requires at least 5 papers before analysis can start', async () => {
    api.uploadPapers.mockResolvedValue(sessionWith(3))
    const user = userEvent.setup()
    renderPage(<Upload />)
    await user.upload(document.getElementById('pdf-input'), [pdf('a.pdf'), pdf('b.pdf'), pdf('c.pdf')])
    expect(await screen.findByText(/Please upload at least 5 PDFs \(you have 3\)/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Run analysis/ })).toBeDisabled()
    expect(screen.getByText('not detected — enter the year')).toBeInTheDocument()
    expect(screen.getByText('May not be a research paper')).toBeInTheDocument()
    // An undetected year is left empty instead of being silently set to a default.
    expect(screen.getByLabelText('Year', { selector: '#year-f0' })).toHaveValue(null)
  })

  it('sends corrected years and starts the analysis', async () => {
    api.uploadPapers.mockResolvedValue(sessionWith(5))
    api.updateYears.mockImplementation((sid, years) => {
      const s = sessionWith(5)
      s.files.forEach((f) => years[f.file_id] && (f.year = years[f.file_id]))
      return Promise.resolve(s)
    })
    api.startAnalysis.mockResolvedValue({ job_id: 'job1', status: 'queued', step: 0, total: 9, progress: 0, message: 'Queued' })
    const user = userEvent.setup()
    renderPage(<Upload />)
    await user.upload(document.getElementById('pdf-input'), ['a', 'b', 'c', 'd', 'e'].map((n) => pdf(`${n}.pdf`)))

    const year = await screen.findByLabelText('Year', { selector: '#year-f0' })
    await user.clear(year)
    await user.type(year, '2017')
    await user.click(screen.getByRole('button', { name: /Run analysis/ }))

    await waitFor(() => expect(api.startAnalysis).toHaveBeenCalledWith('s'.repeat(32)))
    expect(api.updateYears).toHaveBeenCalledWith('s'.repeat(32), { f0: 2017 })
    expect(await screen.findByText(/Queued — another analysis is running/)).toBeInTheDocument()
    expect(sessionStorage.getItem('pg.activeJob')).toBe('"job1"') // survives a refresh
  })

  it('blocks out-of-range years', async () => {
    api.uploadPapers.mockResolvedValue(sessionWith(5))
    const user = userEvent.setup()
    renderPage(<Upload />)
    await user.upload(document.getElementById('pdf-input'), ['a', 'b', 'c', 'd', 'e'].map((n) => pdf(`${n}.pdf`)))
    const year = await screen.findByLabelText('Year', { selector: '#year-f1' })
    await user.clear(year)
    await user.type(year, '1800')
    expect(year).toHaveAttribute('aria-invalid', 'true')
    await user.click(screen.getByRole('button', { name: /Run analysis/ }))
    expect(await screen.findByText(/Every publication year must be between 1950 and 2030/)).toBeInTheDocument()
    expect(api.startAnalysis).not.toHaveBeenCalled()
  })
})
