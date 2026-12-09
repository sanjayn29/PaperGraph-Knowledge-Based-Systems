# 🚀 PaperGraph — Setup & Contribution Guide

> A synergistic **Temporal Graph Neural Network (SE-TGN) + Large Language Model (LLM)** framework for scientific research discovery.

---

## ✅ Prerequisites

Make sure you have the following installed on your machine:

1. **Python 3.11+**: Check with `python --version`. *(On Windows, make sure "Add Python to PATH" is checked).*
2. **Node.js 20+ and npm** (for the React frontend): Check with `node --version`.
3. **Git**: Check with `git --version`.

---

## 📥 Quick Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/PaperGraph.git
cd PaperGraph
```

### 2. Create and activate a virtual environment
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
cd research_discovery
pip install -r requirements.txt
```

> **For PyTorch and Graph Neural Network Acceleration (SE-TGN & GCN):**
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install torch-geometric scikit-learn
> ```

### 4. Configure your Gemini API key (Optional for LLM features)
Copy `research_discovery/.env.example` to `research_discovery/.env` and fill in your key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```
The key is read only by the Python backend. It is never sent to the browser.

### 5. Install the frontend
From the repository root:
```bash
npm install
```
This also installs the packages in `frontend/`.

### 6. Launch the application (one command)
From the repository root:
```bash
npm run dev
```
Running `npm run dev` inside `frontend/` does the same thing. To start only the Vite server, use `npm run dev:frontend`.

This starts the FastAPI backend on port 8000 and waits until it is ready. It then starts the React frontend at [http://localhost:5173](http://localhost:5173). Press `Ctrl+C` once to stop both.

The launcher looks for Python in `.venv/` or `venv/` (repository root or `research_discovery/`), then on your PATH. Set `PAPERGRAPH_PYTHON` to use a different interpreter. If a backend package is missing, the launcher prints the exact `pip install` command. If port 8000 or 5173 is already in use, it says so and exits.

Interactive API documentation is served at [http://localhost:8000/docs](http://localhost:8000/docs).

### Alternative: launch in two terminals

**Terminal 1: FastAPI backend** (from `research_discovery/`, with the virtual environment active)
```bash
uvicorn main:app --reload --port 8000
```
Interactive API documentation is served at [http://localhost:8000/docs](http://localhost:8000/docs).

**Terminal 2: React frontend** (from `frontend/`)
```bash
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser. The Vite dev server forwards `/api` requests to the backend on port 8000.

For a production build, run `npm run build` in `frontend/`. The static output in `frontend/dist/` must be served from the same origin as the API, or with `VITE_API_BASE_URL` pointing at it and that origin listed in `PAPERGRAPH_CORS_ORIGINS`.

---

## 🧪 Running Tests

**Backend** (from `research_discovery/`): 155 tests across temporal graphs, SE-TGN, evaluators, processors, pipeline regressions, and the REST API.

```bash
python -m pytest tests/ -v
```

**Frontend** (from `frontend/`): component, hook, and API-client tests with Vitest.

```bash
npm test
```

---

## 📚 Documentation & Technical Details

* **Technical Reference & Pipeline Math:** Read [`research_discovery/PROJECT_EXPLAINER.md`](research_discovery/PROJECT_EXPLAINER.md)
* **Architecture & Model Details:** Read [`research_discovery/README.md`](research_discovery/README.md)