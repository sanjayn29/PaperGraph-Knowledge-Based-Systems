import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

/**
 * Renders LLM-generated Markdown safely: raw HTML is skipped (never injected),
 * and links open in a new tab without referrer/opener access.
 */
export function Markdown({ children }) {
  return (
    <div className="prose-pg">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        components={{
          a: ({ href, children: c }) => (
            <a href={href} target="_blank" rel="noopener noreferrer nofollow">
              {c}
            </a>
          ),
          img: () => null,
        }}
      >
        {String(children ?? '')}
      </ReactMarkdown>
    </div>
  )
}
