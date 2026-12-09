import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { invalidate } from '../hooks/useResource'
import Assistant from '../pages/analysis/Assistant'
import { config } from './fixtures'
import { renderPage } from './renderWithProviders'

vi.mock('../services/api', async (orig) => {
  const real = await orig()
  return { ...real, api: { config: vi.fn(), section: vi.fn(), assistant: vi.fn() } }
})
const { api } = await import('../services/api')

beforeEach(() => {
  invalidate('')
  vi.clearAllMocks()
  api.config.mockResolvedValue(config)
  api.section.mockResolvedValue({ final_result: { research_questions: ['How do X and Y interact?'] } })
})

const ctx = { analysisId: 'analysis_a', overview: { top_connection: 'X + Y' } }

describe('Research assistant', () => {
  it('sends a preset question with prior history and renders the markdown reply', async () => {
    api.assistant.mockResolvedValue({ reply: '### Supporting Papers in Corpus\n\n- **Paper A** (2020)', llm_available: false })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.click(await screen.findByRole('button', { name: 'Supporting papers?' }))

    expect(api.assistant).toHaveBeenCalledWith('analysis_a', 'Which papers in the corpus support this connection?', [
      {
        role: 'assistant',
        content:
          'Hello! I am your PaperGraph Research Assistant. Ask me anything about your uploaded corpus, top recommendations, research gaps, or experimental methodologies.',
      },
    ])
    expect(await screen.findByRole('heading', { name: 'Supporting Papers in Corpus' })).toBeInTheDocument()
    expect(screen.getByText('Paper A').tagName).toBe('STRONG')
  })

  it('keeps chat history per analysis', async () => {
    api.assistant.mockResolvedValue({ reply: 'Answer for A', llm_available: false })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.type(await screen.findByLabelText('Ask a research question'), 'Question for A{Enter}')
    await screen.findByText('Answer for A')
    expect(JSON.parse(localStorage.getItem('pg.chat.analysis_a'))).toHaveLength(3)
    expect(localStorage.getItem('pg.chat.analysis_b')).toBeNull()
  })

  it('shows an error when the request fails', async () => {
    api.assistant.mockRejectedValue({ response: { status: 500, data: { detail: 'Internal server error. Check the server logs.' } } })
    const user = userEvent.setup()
    renderPage(<Assistant />, { outletContext: ctx })
    await user.click(await screen.findByRole('button', { name: 'Why recommended?' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Internal server error')
  })
})
