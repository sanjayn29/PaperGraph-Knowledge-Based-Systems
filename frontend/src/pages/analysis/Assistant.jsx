import { Bot, Eraser, Loader2, SendHorizontal, User } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { Badge, Button, Card } from '../../components/common'
import { Markdown } from '../../components/common/Markdown'
import { useConfig } from '../../context/ConfigContext'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { errorMessage, api } from '../../services/api'
import { cn } from '../../utils/cn'
import { KEYS, storage } from '../../utils/storage'

// Shown locally only — the greeting is never sent to the backend as conversation history.
const GREETING =
  'Hello! I am your PaperGraph Research Assistant. Ask me anything about your uploaded corpus, top recommendations, research gaps, or experimental methodologies.'

// Bounds on what is stored in localStorage and sent with each question.
export const MAX_STORED_MESSAGES = 50
export const MAX_HISTORY_SENT = 8

const SOURCE_BADGE = {
  gemini: { text: 'Gemini', tone: 'brand' },
  rule_based: { text: 'Rule-based', tone: 'neutral' },
  insufficient_evidence: { text: 'Not in corpus', tone: 'warning' },
}

export default function Assistant() {
  const { analysisId, overview } = useOutletContext()
  // Remount per analysis so one analysis' conversation can never be written under another's key.
  return <Chat key={analysisId} analysisId={analysisId} overview={overview} />
}

function Chat({ analysisId, overview }) {
  const { data: config } = useConfig()
  const insights = useAnalysisSection(analysisId, 'insights')
  const greeting = GREETING
  const key = KEYS.chat(analysisId)

  // Chat history belongs to this analysis only (stored per analysis id).
  const [messages, setMessages] = useState(() => storage.get(key, null) || [{ role: 'assistant', content: greeting, greeting: true }])
  const [input, setInput] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState(null)
  const endRef = useRef(null)

  useEffect(() => {
    storage.set(key, messages.slice(-MAX_STORED_MESSAGES))
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, key])

  const ask = async (text) => {
    const query = text.trim()
    if (!query || pending) return
    // Real exchanges only: no greeting, no failed requests, most recent first-N.
    const history = messages
      .filter((m) => !m.error && !m.greeting && m.content !== greeting)
      .slice(-MAX_HISTORY_SENT)
    setMessages((m) => [...m, { role: 'user', content: query }].slice(-MAX_STORED_MESSAGES))
    setInput('')
    setPending(true)
    setError(null)
    try {
      const res = await api.assistant(
        analysisId,
        query,
        history.map(({ role, content }) => ({ role, content })),
      )
      setMessages((m) =>
        [...m, { role: 'assistant', content: res.reply, source: res.source, model: res.model }].slice(-MAX_STORED_MESSAGES),
      )
    } catch (err) {
      setError(errorMessage(err))
      setMessages((m) => [...m, { role: 'assistant', content: `Request failed: ${errorMessage(err)}`, error: true }])
    } finally {
      setPending(false)
    }
  }

  const clear = () => setMessages([{ role: 'assistant', content: greeting, greeting: true }])
  const presets = config?.assistant_presets || []
  const suggestions = insights.data?.final_result?.research_questions || []

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_18rem]">
      <Card className="flex h-[calc(100vh-15rem)] min-h-[28rem] flex-col">
        <div className="flex items-center justify-between gap-2 border-b border-gray-100 px-4 py-3 dark:border-gray-800">
          <div>
            <h2 className="text-sm font-semibold text-gray-900 dark:text-gray-100">Research assistant</h2>
            <p className="text-xs text-gray-500 dark:text-gray-400">Answers are grounded in this analysis’ corpus only.</p>
          </div>
          <div className="flex items-center gap-2">
            <Badge tone={config?.status?.llm ? 'success' : 'warning'}>
              {config?.status?.llm ? 'Gemini configured' : 'Rule-based fallback'}
            </Badge>
            <Button variant="ghost" size="sm" icon={Eraser} onClick={clear} disabled={pending}>
              Clear
            </Button>
          </div>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4" role="log" aria-live="polite" aria-label="Conversation">
          {messages.map((m, i) => (
            <Message key={i} m={m} />
          ))}
          {pending && (
            <div className="flex items-center gap-2 text-sm text-gray-500 dark:text-gray-400">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> Analyzing corpus context…
            </div>
          )}
          <div ref={endRef} />
        </div>

        <form
          className="border-t border-gray-100 p-3 dark:border-gray-800"
          onSubmit={(e) => {
            e.preventDefault()
            ask(input)
          }}
        >
          <div className="flex items-end gap-2">
            <label htmlFor="assistant-input" className="sr-only">
              Ask a research question
            </label>
            <textarea
              id="assistant-input"
              rows={2}
              value={input}
              maxLength={4000}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  ask(input)
                }
              }}
              placeholder="Ask a research question about this analysis…"
              className="input resize-none"
              disabled={pending}
            />
            <Button type="submit" icon={SendHorizontal} disabled={!input.trim() || pending} aria-label="Send">
              <span className="hidden sm:inline">Send</span>
            </Button>
          </div>
          {error && (
            <p role="alert" className="mt-2 text-xs text-red-600 dark:text-red-400">
              {error}
            </p>
          )}
        </form>
      </Card>

      <div className="space-y-4">
        <Card className="p-4">
          <h3 className="label mb-2">Quick queries</h3>
          <div className="flex flex-col gap-1.5">
            {presets.map((p) => (
              <Button key={p.key} variant="secondary" size="sm" className="justify-start" disabled={pending} onClick={() => ask(p.question)} title={p.question}>
                {p.label}
              </Button>
            ))}
          </div>
        </Card>
        {suggestions.length > 0 && (
          <Card className="p-4">
            <h3 className="label mb-2">Suggested research questions</h3>
            <p className="mb-2 text-[11px] text-gray-500 dark:text-gray-400">From the generated insight for {overview?.top_connection || 'the top candidate'}.</p>
            <div className="flex flex-col gap-1.5">
              {suggestions.map((q, i) => (
                <button
                  key={i}
                  disabled={pending}
                  onClick={() => ask(q)}
                  className="rounded-lg border border-gray-200 px-2.5 py-2 text-left text-xs text-gray-700 hover:bg-gray-50 disabled:opacity-50 dark:border-gray-800 dark:text-gray-300 dark:hover:bg-gray-800"
                >
                  {q}
                </button>
              ))}
            </div>
          </Card>
        )}
        <p className="text-[11px] leading-snug text-gray-500 dark:text-gray-400">
          When a question is not supported by the uploaded corpus, the assistant replies that it could not find sufficient evidence instead of guessing.
        </p>
      </div>
    </div>
  )
}

function Message({ m }) {
  const isUser = m.role === 'user'
  return (
    <div className={cn('flex gap-3', isUser && 'flex-row-reverse')}>
      <div
        className={cn(
          'flex h-7 w-7 shrink-0 items-center justify-center rounded-full',
          isUser ? 'bg-brand-600 text-white' : 'bg-gray-100 text-gray-600 dark:bg-gray-800 dark:text-gray-300',
        )}
        aria-hidden
      >
        {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
      </div>
      <div
        className={cn(
          'max-w-[85%] rounded-xl px-3.5 py-2.5',
          isUser
            ? 'bg-brand-600 text-sm text-white'
            : m.error
              ? 'border border-red-200 bg-red-50 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300'
              : 'bg-gray-50 dark:bg-gray-800/60',
        )}
      >
        <span className="sr-only">{isUser ? 'You said:' : 'Assistant:'}</span>
        {isUser || m.error ? <p className="whitespace-pre-wrap">{m.content}</p> : <Markdown>{m.content}</Markdown>}
        {!isUser && SOURCE_BADGE[m.source] && (
          <div className="mt-1.5">
            <Badge tone={SOURCE_BADGE[m.source].tone} title={m.model ? `Model: ${m.model}` : undefined}>
              {SOURCE_BADGE[m.source].text}
            </Badge>
          </div>
        )}
      </div>
    </div>
  )
}
