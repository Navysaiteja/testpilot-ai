# TestPilot AI

TestPilot AI is an autonomous website quality assurance (QA) agent built on a custom, framework-free agent harness. Given a testing objective and an authorized target URL, it explores web applications using Playwright, observes console/network/layout state, recovers from failures, and produces evidence-backed bug reports.

## Problem & Motivation

Manual end-to-end QA is slow and brittle, while naive "LLM + browser" scripts often suffer from hallucinated bug reports, runaway token loops, leaked credentials, and unguarded browser navigation (SSRF/prompt injection). TestPilot AI solves this by separating **runtime infrastructure** (the Agent Harness) from **execution coordination** (the Orchestrator) and **domain tools** (Playwright + QA verification), with strict code-enforced guardrails and evidence-backed bug verification.

## Core Features

- **Custom Agent Harness (No Agent Frameworks)**: Built from scratch in Python with FastAPI, Pydantic, `google-genai`, Playwright, and SQLite—no LangChain, LangGraph, CrewAI, or Google ADK.
- **Native Gemini Function Calling (`google-genai`)**: Explicit `generate_content()` protocol with automatic function calling disabled, lossless `thought_signature` preservation, bounded exponential backoff retries, and automatic fallback (`GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite`) on transient/quota errors.
- **9 Playwright Browser Tools**: `navigate`, `inspect_page`, `click`, `fill`, `get_console_errors`, `get_network_errors`, `screenshot`, `resize_viewport`, and `reset_page` inside isolated per-run browser contexts.
- **Code-Enforced Security & Guardrails**: Same-site `www`/HTTPS origin allowlisting, SSRF/credentialed-URL/redirect blocking, destructive HTTP method (`DELETE`/`PUT`/`PATCH`) interception, webpage prompt-injection sanitization, step/tool/token/time budgets, loop detection, and secret redaction.
- **Evidence-Backed Bug Verification**: `BugVerifier` requires actual observed defect signals (`console_error`, `network_error >= 400`, `horizontal_overflow`, or failed browser actions) before marking findings `verified`, rejecting uncorroborated claims (`unable_to_verify`) and deduplicating findings in SQLite (WAL mode).
- **Real-Time Observability & React UI**: Sequenced SQLite traces, `RunMetrics`, Server-Sent Events (`GET /runs/{run_id}/stream`), a minimal React + TypeScript + Tailwind UI (Dashboard, New Test with Live/Offline Demo toggle, Live Execution, QA Report, Run History, Diagnostics, Evaluation).

See [docs/architecture.md](docs/architecture.md) for sequence diagrams and protocol details, and [AI_TRANSCRIPT.md](AI_TRANSCRIPT.md) for the condensed development transcript.

## Agent Harness Architecture

```mermaid
flowchart TB
    UI["React + TypeScript UI / API Client"] --> API["FastAPI Backend (Auth, Rate Limit, SSE)"]
    API --> Harness["Agent Harness (Runtime Lifecycle & Wiring)"]

    subgraph HarnessBoundary["Custom Agent Harness"]
        direction TB
        Harness --> Orchestrator["Orchestrator (Step Loop & Recovery)"]
        Harness --> Memory["Memory Manager (SQLite History)"]
        Harness --> Context["Context Manager (Token Budget & Compaction)"]
        Harness --> Trace["Observability (Events, Metrics, SSE)"]
        Harness --> Guardrails["Guardrails (Budgets, Loops, Redaction)"]

        Orchestrator --> Context
        Orchestrator --> LLM["LLMClient / GeminiLLMClient (AFC Disabled)"]
        Orchestrator --> Executor["ToolExecutor (Schema, Policy, Timeouts)"]
        Executor --> Registry["ToolRegistry (Provider-Independent)"]
        Executor --> Browser["BrowserSession (Playwright + SSRF/Route Guard)"]
        Executor --> QATools["QA Tools (Evidence & Bug Recording)"]
    end

    Browser --> Target["Authorized Target Website"]
    Harness --> Verifier["Post-Run Hook: BugVerifier & QAReport"]
```

### Component Responsibilities

- **Orchestrator (`testpilot.orchestrator`)**: Coordinates the perceive-reason-act loop, dispatches tool calls to `ToolExecutor`, feeds structured error observations back to Gemini for recovery, and persists state after every step.
- **Tool Registry & Executor (`testpilot.tools`)**: Stores `ToolDefinition`s, exports sanitized Gemini `FunctionDeclaration` schemas, validates arguments with Pydantic, enforces `ExecutionPolicy`, and runs sync/async tools under bounded timeouts.
- **Memory Manager (`testpilot.memory`)**: Persists chronological per-session history in SQLite, including lossless `types.Content` and opaque `thought_signature` bytes across restarts.
- **Context Manager (`testpilot.context`)**: Preserves `system_instruction`, the original user goal, and atomic `(MODEL function_call, TOOL function_response)` pairs while compacting older turns within `context_max_tokens` (default `8000`).
- **Guardrails (`testpilot.guardrails`)**: Enforces `max_steps`, `max_tool_calls`, `max_total_tokens`, `timeout_seconds`, `max_repeated_tool_calls`, `max_consecutive_tool_failures`, SSRF/redirect checks, and secret redaction.

## Local Setup

### Prerequisites

- Python 3.11+
- Node.js 20+ (for the React frontend)

### Backend Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
playwright install chromium
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` for live Gemini runs (offline tests and offline demos run without credentials). Never commit `.env`.

### Running the Full Stack Locally

1. **FastAPI Backend** (`http://127.0.0.1:8000`):
   ```powershell
   .\.venv\Scripts\uvicorn.exe testpilot.api.app:app --reload --port 8000
   ```
2. **Buggy NovaShop Demo Site** (`http://127.0.0.1:8001`, optional test target):
   ```powershell
   .\.venv\Scripts\uvicorn.exe testpilot.demo_site.app:demo_site_app --port 8001
   ```
3. **React Frontend** (`http://localhost:5173`):
   ```bash
   cd frontend
   npm install
   # PowerShell:
   npm run dev
   # Git Bash (binds all interfaces):
   ./node_modules/.bin/vite --host 0.0.0.0 --port 5173
   ```
   *(When `frontend/dist` is built, FastAPI on `http://127.0.0.1:8000` also serves the compiled UI directly.)*

## Deployment (Docker & Railway)

TestPilot AI includes a multi-stage [Dockerfile](Dockerfile) (building `frontend/dist` and bundling Playwright Chromium + FastAPI on port `$PORT`), [docker-compose.yml](docker-compose.yml), [.dockerignore](.dockerignore), and [railway.toml](railway.toml).

### Docker Compose

```bash
cp .env.example .env
# Set GEMINI_API_KEY and API_AUTH_TOKEN in .env
docker compose up --build
```

- FastAPI serves both the API and the compiled React SPA at `http://localhost:8000`, persisting SQLite data in `/app/data/testpilot.db`.

### Railway Deployment

1. Push this repository to GitHub (ensure `.env` and `data/` are excluded).
2. Create a new Railway project from the GitHub repo; Railway automatically detects [railway.toml](railway.toml) and [Dockerfile](Dockerfile).
3. Configure environment variables in Railway:
   - `GEMINI_API_KEY` (required for live runs)
   - `API_AUTH_TOKEN` (recommended for public deployments to protect `/runs` and report endpoints)
   - `API_RATE_LIMIT_PER_MINUTE=30`
   - `AGENT_MAX_STEPS=15`, `AGENT_RUN_TIMEOUT_SECONDS=180`
   - `DATABASE_URL=sqlite:////app/data/testpilot.db` (attach a Railway Volume at `/app/data` for persistence across deploys).
4. Railway health checks `/health` automatically.

## Evaluation Results

Reproduce the benchmark suite:

```powershell
python scripts/run_evaluation.py --mode offline --trials 3
# Or with live Gemini credentials:
python scripts/run_evaluation.py --mode live --trials 3
```

Results are saved to [benchmarks/evaluation_results.json](benchmarks/evaluation_results.json) and displayed in the **Evaluation** UI tab.

### Agent Evaluation (`mode=offline_simulated`, 3 trials vs. NovaShop 4-bug ground truth)

| Variant | Precision | Recall | F1 | False Positives | Coverage | Avg Tokens | Avg Duration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Enhanced Harness (Evidence-Verified)** | 1.00 | 1.00 | 1.00 | 0 | 75% | 944.0 | 9564.7 ms |
| **Minimal Baseline (Unfiltered Claims)** | 0.80 | 1.00 | 0.89 | 3 | 75% | 944.0 | 8363.0 ms |

### Harness Evaluation

- **9 / 9 checks passed** (`100%` pass rate in `6501.2 ms`), verifying invalid/unknown tool calls, SSRF blocking, transient 503 retry backoff, bounded timeouts, token budgets, mid-step cancellation with partial results, error recovery, SQLite memory + `thought_signature` preservation, and isolated browser session cleanup.

## Running Automated Tests

```powershell
# Backend test suite (70 tests)
.\.venv\Scripts\pytest.exe

# Frontend TypeScript check & production bundle
cd frontend && npm run build
```

## Known Limitations & Future Improvements

- **Docker Build Unverified Locally**: The `docker` CLI was not installed in this environment, so the `Dockerfile` image build and Railway deployment should be verified on a Docker-enabled host/CI.
- **External CDNs & Auth Walls**: Sites requiring login/2FA/CAPTCHA or loading critical scripts/APIs from separate third-party domains are blocked or untestable without extending `allowed_origins` and adding session/cookie injection.
- **Single-Process Rate Limiter & SSE Broker**: `EventStreamBroker` and `_SlidingWindowRateLimiter` are in-memory per process; multi-replica deployments would require Redis.
- **DNS Rebinding**: `normalize_origin()` blocks metadata/link-local literal hosts, but does not perform custom DNS pinning for external domains.
- **Visual Bug Verification**: `BugVerifier` corroborates evidence types against `ToolExecutionResult`s rather than running pixel-level vision assertions on screenshots.
