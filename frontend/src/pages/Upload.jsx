import { AlertTriangle, CheckCircle2, FileText, FileUp, Loader2, Play, RotateCcw, Trash2, UploadCloud } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Badge, Button, Card, CardBody, CardHeader, Collapsible, Disclaimer, PageHeader, StatTile } from '../components/common'
import { useConfig } from '../context/ConfigContext'
import { useToast } from '../context/ToastContext'
import { invalidate } from '../hooks/useResource'
import { api, errorMessage } from '../services/api'
import { cn } from '../utils/cn'
import { formatBytes, stripEmoji } from '../utils/format'
import { KEYS, sessionStore } from '../utils/storage'

const DEFAULT_LIMITS = { min_papers: 5, max_papers: 10, min_year: 1950, max_year: 2030, max_file_mb: 50 }

const SOURCE_LABEL = {
  manual: { text: 'entered by you', tone: 'success' },
  citation_header: { text: 'publication header', tone: 'success' },
  arxiv_id: { text: 'arXiv id', tone: 'success' },
  text_regex: { text: 'text scan (low confidence) — please verify', tone: 'warning' },
  pdf_creation_date: { text: 'PDF file date, not publication date — please verify', tone: 'warning' },
  metadata: { text: 'PDF metadata (low confidence) — please verify', tone: 'warning' }, // older sessions
  estimated: { text: 'not detected — enter the year', tone: 'warning' },
}

// Job polling: one stable interval; transient network errors are retried.
const POLL_MS = 1000
const MAX_POLL_FAILURES = 10

export default function Upload() {
  const { data: config } = useConfig()
  const limits = config?.limits || DEFAULT_LIMITS
  const toast = useToast()
  const navigate = useNavigate()

  const [session, setSession] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadPct, setUploadPct] = useState(0)
  const [rejected, setRejected] = useState([])
  const [years, setYears] = useState({}) // file_id -> string being edited
  const [job, setJob] = useState(null)
  const [starting, setStarting] = useState(false)
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef(null)

  // ── Restore an in-progress upload / analysis after a browser refresh ──
  useEffect(() => {
    const sid = sessionStore.get(KEYS.uploadSession)
    if (sid) {
      api
        .getSession(sid)
        .then(applySession)
        .catch(() => sessionStore.remove(KEYS.uploadSession))
    }
    const jid = sessionStore.get(KEYS.activeJob)
    if (jid)
      api
        .jobStatus(jid)
        .then((j) => {
          if (j.status === 'completed') {
            // Finished while this page was closed — go straight to the results.
            sessionStore.remove(KEYS.activeJob)
            sessionStore.remove(KEYS.uploadSession)
            invalidate('history')
            navigate(`/analysis/${j.analysis_id}/insights`, { replace: true })
          } else setJob(j)
        })
        .catch(() => sessionStore.remove(KEYS.activeJob))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const applySession = useCallback((s) => {
    setSession(s)
    sessionStore.set(KEYS.uploadSession, s.session_id)
    setYears(Object.fromEntries(s.files.map((f) => [f.file_id, f.year == null ? '' : String(f.year)])))
  }, [])

  // ── Poll real pipeline progress while a job is active ──
  const jobId = job?.job_id
  const jobActive = Boolean(job) && job.status !== 'completed' && job.status !== 'failed'
  const [pollFailures, setPollFailures] = useState(0)
  useEffect(() => {
    if (!jobId || !jobActive) return
    let cancelled = false
    let failures = 0
    const t = setInterval(async () => {
      try {
        const next = await api.jobStatus(jobId)
        if (cancelled) return
        failures = 0
        setPollFailures(0)
        setJob(next)
        if (next.status === 'completed') {
          sessionStore.remove(KEYS.activeJob)
          sessionStore.remove(KEYS.uploadSession)
          invalidate('history')
          next.warnings?.slice(0, 3).forEach((w) => toast.warning(stripEmoji(w)))
          toast.success('Analysis complete!')
          navigate(`/analysis/${next.analysis_id}/insights`)
        } else if (next.status === 'failed') {
          sessionStore.remove(KEYS.activeJob)
          toast.error(`Analysis failed: ${next.error}`)
        }
      } catch (err) {
        if (cancelled) return
        failures += 1
        setPollFailures(failures)
        // 404: the server restarted and forgot the job — stop. Otherwise keep retrying.
        if (err.response?.status === 404 || failures >= MAX_POLL_FAILURES) {
          toast.error(errorMessage(err))
          sessionStore.remove(KEYS.activeJob)
          setJob(null)
        }
      }
    }, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(t)
    }
  }, [jobId, jobActive, navigate, toast])

  const running = job && (job.status === 'queued' || job.status === 'running')
  const fileCount = session?.file_count || 0
  const locked = running || uploading

  // ── Upload ──
  const handleFiles = async (fileList) => {
    const files = Array.from(fileList || [])
    if (!files.length || locked) return
    const local = []
    const valid = []
    for (const f of files) {
      if (!f.name.toLowerCase().endsWith('.pdf')) local.push({ filename: f.name, reason: 'Only PDF files are accepted.' })
      else if (f.size > limits.max_file_mb * 1024 * 1024) local.push({ filename: f.name, reason: `Larger than ${limits.max_file_mb} MB.` })
      else if (session?.files.some((x) => x.filename === f.name)) local.push({ filename: f.name, reason: 'Already added.' })
      else valid.push(f)
    }
    const room = limits.max_papers - fileCount
    if (valid.length > room) {
      valid.splice(room).forEach((f) => local.push({ filename: f.name, reason: `At most ${limits.max_papers} PDFs can be analyzed together.` }))
    }
    setRejected(local)
    if (!valid.length) return
    setUploading(true)
    setUploadPct(0)
    try {
      const res = await api.uploadPapers(valid, session?.session_id, setUploadPct)
      applySession(res)
      setRejected([...local, ...(res.rejected || [])])
      if (job?.status === 'failed') setJob(null)
      toast.success(`${valid.length - (res.rejected?.length || 0)} PDF(s) added`)
    } catch (err) {
      if (err.response?.status === 404 && session) {
        // The server-side upload session expired — start a fresh one.
        sessionStore.remove(KEYS.uploadSession)
        setSession(null)
      }
      toast.error(errorMessage(err))
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  const removeFile = async (fileId) => {
    try {
      applySession(await api.removeFile(session.session_id, fileId))
    } catch (err) {
      toast.error(errorMessage(err))
    }
  }

  const resetAll = async () => {
    if (session && !running) await api.discardSession(session.session_id).catch(() => {})
    sessionStore.remove(KEYS.uploadSession)
    sessionStore.remove(KEYS.activeJob)
    setSession(null)
    setJob(null)
    setYears({})
    setRejected([])
  }

  // An empty year is allowed: the pipeline then estimates it and warns.
  const yearError = (v) => {
    if (v === '' || v == null) return false
    const n = Number(v)
    return !Number.isInteger(n) || n < limits.min_year || n > limits.max_year
  }

  const commitYear = async (fileId) => {
    const value = years[fileId]
    const current = session.files.find((f) => f.file_id === fileId)
    if (!current || value === '' || yearError(value) || Number(value) === current.year) return
    try {
      applySession(await api.updateYears(session.session_id, { [fileId]: Number(value) }))
    } catch (err) {
      toast.error(errorMessage(err))
    }
  }

  // ── Start ──
  const start = async () => {
    if (Object.values(years).some(yearError)) {
      toast.error(`Every publication year must be between ${limits.min_year} and ${limits.max_year}.`)
      return
    }
    setStarting(true)
    try {
      // Persist any year edits that have not been committed yet.
      const pending = Object.fromEntries(
        session.files
          .filter((f) => years[f.file_id] !== '' && Number(years[f.file_id]) !== f.year)
          .map((f) => [f.file_id, Number(years[f.file_id])]),
      )
      if (Object.keys(pending).length) applySession(await api.updateYears(session.session_id, pending))
      const j = await api.startAnalysis(session.session_id)
      sessionStore.set(KEYS.activeJob, j.job_id)
      setJob(j)
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setStarting(false)
    }
  }

  const statusText =
    fileCount === 0 ? 'No files' : fileCount < limits.min_papers ? `Need ${limits.min_papers - fileCount} more` : fileCount > limits.max_papers ? 'Too many' : 'Ready'

  return (
    <>
      <PageHeader
        title="New analysis"
        description={`Upload ${limits.min_papers}–${limits.max_papers} research PDFs to discover potentially underexplored concept connections.`}
        actions={
          session && (
            <Button variant="ghost" icon={RotateCcw} onClick={resetAll} disabled={running}>
              Start over
            </Button>
          )
        }
      />

      <div className="space-y-6">
        {job && (
          <Card>
            <CardBody>
              <JobProgress job={job} onRetry={start} />
              {pollFailures > 0 && jobActive && (
                <p className="mt-2 text-xs text-amber-600 dark:text-amber-400" role="status">
                  Connection problem while checking progress — retrying ({pollFailures}/{MAX_POLL_FAILURES})…
                </p>
              )}
            </CardBody>
          </Card>
        )}

        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault()
            if (!locked) setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            handleFiles(e.dataTransfer.files)
          }}
          className={cn(
            'flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors',
            dragging ? 'border-brand-500 bg-brand-50/60 dark:bg-brand-900/20' : 'border-gray-300 bg-white dark:border-gray-700 dark:bg-gray-900',
            locked && 'opacity-60',
          )}
        >
          {uploading ? (
            <Loader2 className="h-9 w-9 animate-spin text-brand-500" aria-hidden />
          ) : (
            <UploadCloud className="h-9 w-9 text-gray-400" aria-hidden />
          )}
          <p className="mt-3 text-sm font-medium text-gray-900 dark:text-gray-100">
            {uploading ? `Uploading and reading PDFs… ${uploadPct}%` : 'Drag and drop research PDFs here'}
          </p>
          <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
            PDF only · up to {limits.max_file_mb} MB each · scanned/image-only PDFs cannot be analyzed
          </p>
          <input
            ref={inputRef}
            id="pdf-input"
            aria-label="Select PDF files"
            type="file"
            accept="application/pdf,.pdf"
            multiple
            className="sr-only"
            onChange={(e) => handleFiles(e.target.files)}
            disabled={locked}
          />
          <Button variant="secondary" className="mt-4" icon={FileUp} disabled={locked} onClick={() => inputRef.current?.click()}>
            Browse files
          </Button>
        </div>

        {rejected.length > 0 && (
          <div role="alert" className="rounded-xl border border-red-200 bg-red-50/60 p-4 text-sm dark:border-red-900 dark:bg-red-950/20">
            <p className="mb-1 font-medium text-red-800 dark:text-red-300">Some files were not added</p>
            <ul className="list-disc space-y-0.5 pl-5 text-red-700 dark:text-red-300">
              {rejected.map((r, i) => (
                <li key={i}>
                  <strong>{r.filename}</strong>: {r.reason}
                </li>
              ))}
            </ul>
          </div>
        )}

        {session && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <StatTile label="PDFs selected" value={`${fileCount} / ${limits.max_papers}`} icon={FileText} />
              <StatTile label="Total size" value={formatBytes(session.total_size)} />
              <StatTile
                label="Upload status"
                value={
                  <span className={cn('inline-flex items-center gap-1.5 text-lg', session.ready ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400')}>
                    {session.ready ? <CheckCircle2 className="h-5 w-5" /> : <AlertTriangle className="h-5 w-5" />}
                    {statusText}
                  </span>
                }
              />
            </div>

            <Card>
              <CardHeader
                title="Papers & publication years"
                description="Temporal analysis orders concept co-occurrences by publication year. Verify each detected year and correct any that are wrong. Leave a year empty if unknown: it will be estimated and flagged."
              />
              <ul className="divide-y divide-gray-100 dark:divide-gray-800">
                {session.files.map((f) => {
                  const src = SOURCE_LABEL[f.year_source] || SOURCE_LABEL.estimated
                  const invalid = yearError(years[f.file_id])
                  return (
                    <li key={f.file_id} className="px-5 py-3">
                      <div className="flex flex-wrap items-center gap-3">
                        <FileText className="h-4 w-4 shrink-0 text-gray-400" aria-hidden />
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-sm font-medium text-gray-900 dark:text-gray-100" title={f.filename}>
                            {f.filename}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-gray-500 dark:text-gray-400">
                            <span>{formatBytes(f.size)}</span>
                            <Badge tone={src.tone}>
                              {f.detected_year ? `${src.text}: ${f.detected_year}` : src.text}
                            </Badge>
                            {f.preview?.parse_error && <Badge tone="danger">Unreadable: will be skipped</Badge>}
                            {f.looks_like_research === false && !f.preview?.parse_error && (
                              <Badge tone="warning">May not be a research paper</Badge>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <label htmlFor={`year-${f.file_id}`} className="text-xs text-gray-500 dark:text-gray-400">
                            Year
                          </label>
                          <input
                            id={`year-${f.file_id}`}
                            type="number"
                            inputMode="numeric"
                            min={limits.min_year}
                            max={limits.max_year}
                            step={1}
                            value={years[f.file_id] ?? ''}
                            placeholder="unknown"
                            disabled={running}
                            aria-invalid={invalid}
                            onChange={(e) => setYears((y) => ({ ...y, [f.file_id]: e.target.value }))}
                            onBlur={() => commitYear(f.file_id)}
                            className={cn('input w-24 tabular-nums', invalid && 'border-red-500 focus:border-red-500 focus:ring-red-500/20')}
                          />
                          <Button
                            variant="ghost"
                            size="sm"
                            onClick={() => removeFile(f.file_id)}
                            disabled={running}
                            aria-label={`Remove ${f.filename}`}
                          >
                            <Trash2 className="h-4 w-4" />
                          </Button>
                        </div>
                      </div>
                      {f.preview && !f.preview.parse_error && (
                        <Collapsible className="mt-2 shadow-none" title={<span className="text-xs text-gray-600 dark:text-gray-300">Metadata preview</span>}>
                          <dl className="space-y-1.5 text-xs">
                            <div>
                              <dt className="inline font-medium text-gray-700 dark:text-gray-300">Title: </dt>
                              <dd className="inline text-gray-600 dark:text-gray-400">{f.preview.title || '—'}</dd>
                            </div>
                            <div>
                              <dt className="inline font-medium text-gray-700 dark:text-gray-300">Authors: </dt>
                              <dd className="inline text-gray-600 dark:text-gray-400">{f.preview.authors?.join(', ') || 'Not detected'}</dd>
                            </div>
                            <div>
                              <dt className="font-medium text-gray-700 dark:text-gray-300">Abstract</dt>
                              <dd className="mt-0.5 leading-relaxed text-gray-600 dark:text-gray-400">{f.preview.abstract || '—'}</dd>
                            </div>
                          </dl>
                        </Collapsible>
                      )}
                    </li>
                  )
                })}
              </ul>
            </Card>

            {fileCount < limits.min_papers && (
              <p role="status" className="text-sm text-amber-700 dark:text-amber-400">
                Please upload at least {limits.min_papers} PDFs (you have {fileCount}). A minimum of {limits.min_papers} papers is required for meaningful co-occurrence analysis.
              </p>
            )}

            <Card>
              <CardBody className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="text-sm text-gray-600 dark:text-gray-300">
                    The pipeline extracts concepts, builds the co-occurrence graph, runs SE-TGN (when available), ranks candidates, and evaluates the
                    top {config?.top_candidates_evaluated ?? 3} with CREF/GIC when Gemini is configured.
                  </div>
                  <Button size="lg" icon={Play} onClick={start} loading={starting} disabled={!session.ready || running || uploading}>
                    Run analysis
                  </Button>
                </div>
              </CardBody>
            </Card>
          </>
        )}

        <Disclaimer />
      </div>
    </>
  )
}

function JobProgress({ job, onRetry }) {
  if (job.status === 'failed') {
    return (
      <div role="alert" className="rounded-lg border border-red-200 bg-red-50/60 p-4 text-sm dark:border-red-900 dark:bg-red-950/20">
        <p className="font-medium text-red-800 dark:text-red-300">Analysis failed</p>
        <p className="mt-1 text-red-700 dark:text-red-300">{job.error}</p>
        {job.warnings?.length > 0 && (
          <ul className="mt-2 list-disc space-y-0.5 pl-5 text-xs text-red-700 dark:text-red-300">
            {job.warnings.map((w, i) => (
              <li key={i}>{stripEmoji(w)}</li>
            ))}
          </ul>
        )}
        <Button variant="secondary" size="sm" className="mt-3" icon={RotateCcw} onClick={onRetry}>
          Retry analysis
        </Button>
      </div>
    )
  }
  return (
    <div className="space-y-2" aria-live="polite">
      <div className="flex items-center justify-between text-xs">
        <span className="inline-flex items-center gap-2 text-gray-700 dark:text-gray-300">
          <Loader2 className="h-3.5 w-3.5 animate-spin text-brand-500" aria-hidden />
          {job.status === 'queued' ? 'Queued — another analysis is running' : `Step ${job.step}/${job.total} — ${stripEmoji(job.message)}`}
        </span>
        <span className="tabular-nums text-gray-500">{job.progress}%</span>
      </div>
      <div
        className="h-2 overflow-hidden rounded-full bg-gray-100 dark:bg-gray-800"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={job.progress}
        aria-label="Analysis progress"
      >
        <div className="h-full rounded-full bg-brand-500 transition-[width] duration-500" style={{ width: `${Math.max(3, job.progress)}%` }} />
      </div>
      <p className="text-xs text-gray-500 dark:text-gray-400">
        Analysis runs on the server — you can keep this page open or come back to it; refreshing will resume progress tracking.
      </p>
    </div>
  )
}
