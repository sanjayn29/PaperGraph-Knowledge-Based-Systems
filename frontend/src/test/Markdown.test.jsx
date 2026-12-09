import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { Markdown } from '../components/common/Markdown'

describe('Markdown (LLM output rendering)', () => {
  it('renders markdown formatting', () => {
    render(<Markdown>{'### Title\n\n- **bold** item'}</Markdown>)
    expect(screen.getByRole('heading', { name: 'Title' })).toBeInTheDocument()
    expect(screen.getByText('bold').tagName).toBe('STRONG')
  })
  it('never injects raw HTML from generated content', () => {
    const { container } = render(<Markdown>{'Hi <script>alert(1)</script><img src=x onerror="alert(2)"> <b>raw</b>'}</Markdown>)
    expect(container.querySelector('script')).toBeNull()
    expect(container.querySelector('img')).toBeNull()
    expect(container.querySelector('b')).toBeNull()
  })
  it('opens links safely', () => {
    render(<Markdown>{'[site](https://example.org)'}</Markdown>)
    const a = screen.getByRole('link', { name: 'site' })
    expect(a).toHaveAttribute('rel', expect.stringContaining('noopener'))
    expect(a).toHaveAttribute('target', '_blank')
  })
})
