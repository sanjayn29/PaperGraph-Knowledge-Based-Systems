import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { invalidate } from '../hooks/useResource'
import Predictions from '../pages/analysis/Predictions'
import { candidates, config, personalizedAfter, personalizedNone } from './fixtures'
import { renderPage } from './renderWithProviders'

vi.mock('../services/api', async (orig) => {
  const real = await orig()
  return { ...real, api: { config: vi.fn(), section: vi.fn(), feedback: vi.fn() } }
})
const { api } = await import('../services/api')

beforeEach(() => {
  invalidate('')
  vi.clearAllMocks()
  api.config.mockResolvedValue(config)
  api.section.mockImplementation((id, section) =>
    Promise.resolve(section === 'predictions' ? { analysis_mode: 'SE-TGN Temporal Analysis', candidates } : personalizedNone),
  )
})

const ctx = { analysisId: 'analysis_test', overview: {} }

describe('Predictions & feedback', () => {
  it('shows the original ranking with model scores and the four feedback actions', async () => {
    renderPage(<Predictions />, { outletContext: ctx })
    expect(await screen.findByText('graph neural network + protein')).toBeInTheDocument()
    expect(screen.getByText('transformer + robotics')).toBeInTheDocument()
    const group = screen.getByRole('group', { name: /Feedback for graph neural network \+ protein/ })
    for (const label of ['Useful', 'High Value', 'Irrelevant', 'Save']) {
      expect(within(group).getByRole('button', { name: label })).toBeInTheDocument()
    }
    expect(api.section).toHaveBeenCalledWith('analysis_test', 'predictions', undefined)
  })

  it('records feedback and shows the re-ranked personalized list with rank movement', async () => {
    api.feedback.mockResolvedValue(personalizedAfter)
    const user = userEvent.setup()
    renderPage(<Predictions />, { outletContext: ctx })
    const group = await screen.findByRole('group', { name: /Feedback for transformer \+ robotics/ })
    await user.click(within(group).getByRole('button', { name: 'High Value' }))

    expect(api.feedback).toHaveBeenCalledWith('analysis_test', {
      candidate_id: 'cand_002',
      concept_a: 'transformer',
      concept_b: 'robotics',
      feedback_type: 'highly_relevant',
    })
    expect(await screen.findByText('Marked as High Value!')).toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: /Personalized ranking/ }))
    expect(screen.getByText(/Personalized layer active/)).toBeInTheDocument()
    const items = screen.getAllByRole('listitem').filter((li) => li.className.includes('card'))
    expect(within(items[0]).getByText('transformer + robotics')).toBeInTheDocument()
    expect(within(items[0]).getByText('+1')).toBeInTheDocument()
    expect(within(items[0]).getByText(/orig\. 0\.700/)).toBeInTheDocument()
  })

  it('filters candidates by search text (debounced)', async () => {
    const user = userEvent.setup()
    renderPage(<Predictions />, { outletContext: ctx })
    await screen.findByText('graph neural network + protein')
    await user.type(screen.getByRole('searchbox', { name: 'Search candidates' }), 'robot')
    await waitFor(() => expect(screen.queryByText('graph neural network + protein')).not.toBeInTheDocument())
    expect(screen.getByText('transformer + robotics')).toBeInTheDocument()
  })
})
