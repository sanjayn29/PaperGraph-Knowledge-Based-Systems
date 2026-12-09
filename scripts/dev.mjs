#!/usr/bin/env node
/**
 * One-command launcher for PaperGraph (run from the repo root: `npm run dev`).
 *
 * 1. Finds the project's Python (.venv / venv, else `python` on PATH) and checks
 *    the backend dependencies are installed.
 * 2. Installs the frontend's npm packages if they are missing.
 * 3. Starts the FastAPI backend on :8000 and waits until /api/health answers.
 * 4. Starts the Vite dev server on :5173 (it proxies /api to the backend).
 * Ctrl+C stops both. Uses only Node built-ins.
 */
import { spawn, spawnSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import net from 'node:net'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const BACKEND_DIR = path.join(ROOT, 'research_discovery')
const FRONTEND_DIR = path.join(ROOT, 'frontend')
const BACKEND_PORT = Number(process.env.PAPERGRAPH_BACKEND_PORT || 8000)
const FRONTEND_PORT = Number(process.env.PAPERGRAPH_FRONTEND_PORT || 5173)
const isWin = process.platform === 'win32'

const say = (msg) => console.log(`[papergraph] ${msg}`)
const fail = (msg) => {
  console.error(`\n[papergraph] ERROR: ${msg}\n`)
  process.exit(1)
}

function findPython() {
  const rel = isWin ? ['Scripts', 'python.exe'] : ['bin', 'python']
  const candidates = [
    process.env.PAPERGRAPH_PYTHON,
    path.join(ROOT, '.venv', ...rel),
    path.join(ROOT, 'venv', ...rel),
    path.join(BACKEND_DIR, '.venv', ...rel),
    path.join(BACKEND_DIR, 'venv', ...rel),
  ].filter(Boolean)
  const local = candidates.find((p) => existsSync(p))
  if (local) return local
  for (const cmd of isWin ? ['python', 'py'] : ['python3', 'python']) {
    if (spawnSync(cmd, ['--version'], { stdio: 'ignore' }).status === 0) return cmd
  }
  fail('Python was not found. Create a virtual environment in .venv and run:\n  pip install -r research_discovery/requirements.txt')
}

function checkPythonDeps(python) {
  const probe = 'import fastapi, uvicorn, multipart, fitz, networkx, sentence_transformers, sklearn, dotenv'
  const r = spawnSync(python, ['-c', probe], { cwd: BACKEND_DIR, encoding: 'utf8' })
  if (r.status !== 0) {
    const missing = (r.stderr.match(/No module named '([^']+)'/) || [])[1]
    fail(
      `Backend dependency missing${missing ? ` (${missing})` : ''} for ${python}.\n` +
        `Install them with:\n  "${python}" -m pip install -r research_discovery/requirements.txt`,
    )
  }
}

// A port is busy if anything accepts a connection on it over IPv4 or IPv6
// (Vite binds "localhost", which is ::1 on many Windows machines).
const acceptsOn = (port, host) =>
  new Promise((resolve) => {
    const sock = net.connect({ port, host })
    const done = (busy) => {
      sock.destroy()
      resolve(busy)
    }
    sock.once('connect', () => done(true))
    sock.once('error', () => done(false))
    sock.setTimeout(1000, () => done(false))
  })
const portFree = async (port) => !(await acceptsOn(port, '127.0.0.1')) && !(await acceptsOn(port, '::1'))

async function waitForBackend(child, timeoutMs = 180000) {
  const url = `http://127.0.0.1:${BACKEND_PORT}/api/health`
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (child.exitCode !== null) fail('The backend exited during startup; see the messages above.')
    try {
      const res = await fetch(url)
      if (res.ok) return
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 750))
  }
  fail(`The backend did not answer ${url} within ${timeoutMs / 1000}s.`)
}

const children = []
function shutdown(code = 0) {
  for (const c of children) if (c.exitCode === null) c.kill()
  process.exit(code)
}
process.on('SIGINT', () => shutdown(0))
process.on('SIGTERM', () => shutdown(0))

// ── Preflight ─────────────────────────────────────────────────────────────
const python = findPython()
say(`Python: ${python}`)
checkPythonDeps(python)

if (!existsSync(path.join(FRONTEND_DIR, 'node_modules', 'vite'))) {
  say('Installing frontend packages (first run only)…')
  const r = spawnSync('npm', ['install'], { cwd: FRONTEND_DIR, stdio: 'inherit', shell: isWin })
  if (r.status !== 0) fail('npm install in frontend/ failed.')
}

if (!(await portFree(BACKEND_PORT)))
  fail(`Port ${BACKEND_PORT} is already in use. Stop the other process (an earlier PaperGraph run?) and try again.`)
if (!(await portFree(FRONTEND_PORT)))
  fail(`Port ${FRONTEND_PORT} is already in use. Stop the other process (an earlier "npm run dev"?) and try again.`)

// ── Backend ───────────────────────────────────────────────────────────────
say(`Starting backend on http://localhost:${BACKEND_PORT} (loading models can take a moment)…`)
const backend = spawn(python, ['-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', String(BACKEND_PORT)], {
  cwd: BACKEND_DIR,
  stdio: 'inherit',
  env: { ...process.env, PYTHONUNBUFFERED: '1' },
})
children.push(backend)
backend.on('exit', (code) => {
  if (children.length > 1) say(`Backend stopped (exit code ${code}).`)
  shutdown(code ?? 1)
})
await waitForBackend(backend)

// ── Frontend ──────────────────────────────────────────────────────────────
say('Backend ready. Starting frontend…')
const vite = spawn(process.execPath, [path.join(FRONTEND_DIR, 'node_modules', 'vite', 'bin', 'vite.js'), '--port', String(FRONTEND_PORT), '--strictPort', ...process.argv.slice(2)], {
  cwd: FRONTEND_DIR,
  stdio: 'inherit',
  env: { ...process.env, VITE_DEV_PROXY_TARGET: `http://127.0.0.1:${BACKEND_PORT}` },
})
children.push(vite)
vite.on('exit', (code) => shutdown(code ?? 1))
say(`Open http://localhost:${FRONTEND_PORT} — press Ctrl+C to stop both servers.`)
