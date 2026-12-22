# Multi-Agent Research Platform

A full-stack research automation platform powered by **LangGraph**, **pandas / SciPy / statsmodels**, **arXiv API**, **FastAPI + SQLite**, and a **Next.js (TypeScript) + React Flow** frontend.

Given a CSV dataset, a research question, and an optional literature topic, the platform profiles the data, searches arXiv, formulates testable hypotheses, runs deterministic statistical tests, critiques methodology with a bounded retry loop, and produces an exploratory Markdown report.

---

## Architecture

```mermaid
flowchart LR
    UI["Next.js + React Flow Frontend (/api/* rewrites)"] --> API["FastAPI + SQLite (127.0.0.1:8000, 1 worker)"]
    API --> Lead["Research Lead"]
    Lead --> Lit["Literature (arXiv API)"]
    Lit --> Data["Data (pandas profile)"]
    Data --> Hyp["Hypothesis"]
    Hyp --> Exp["Experiment (pandas / SciPy / statsmodels)"]
    Exp --> Critic["Critic (Python method checks)"]
    Critic -- "Retry on method error (max 2)" --> Hyp
    Critic -- "Approved or max retries" --> Rep["Report (Markdown)"]
```

---

## Agent Roles

Each agent lives in its own module under `agents/`:

1. **Research Lead (`agents/research_lead.py`)**: Frames the research objective and initializes shared `ResearchState` (`state.py`) and loop counters.
2. **Literature (`agents/literature.py`, `arxiv_client.py`)**: Queries the public arXiv API (`https://export.arxiv.org/api/query`, no key required) using `--topic` (if provided) or `--question`. Returns up to 5 verbatim papers labelled `"possibly related"`, or continues gracefully if offline/empty.
3. **Data (`agents/data.py`, `stats_engine.py`)**: Loads the CSV with `pandas`, detects and excludes identifier columns (`id_columns`), and profiles numeric/categorical distributions and missingness.
4. **Hypothesis (`agents/hypothesis.py`)**: Generates structured, testable hypotheses strictly from `data_profile` before any results are seen, and validates all referenced column names. On Critic-triggered retries, only revises to fix methodological issues.
5. **Experiment (`agents/experiment.py`, `stats_engine.py`)**: Executes one primary test per hypothesis (defaulting to Welch's *t*-test for two groups), computes effect sizes and 95% CIs, drops incomplete rows per test (reporting `n_dropped`), skips invalid/underpowered tests with explicit reasons, accumulates all tests across retries, and applies Holm-Bonferroni correction.
6. **Critic (`agents/critic.py`)**: Runs authoritative Python method checks (missing results, execution/column errors, missing effect sizes). Never rejects because `p >= 0.05`. Triggers up to `max_retries = 2` retries back to `hypothesis`.
7. **Report (`agents/report.py`)**: Compiles the final Markdown report with a Direct Answer, exploratory Holm-adjusted results, arXiv literature disclaimer, skipped-test reasons, small-sample warnings, execution trace, and per-agent LLM provider usage/fallback reasons.

---

## Setup

### 1. Python Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional Groq Configuration

Copy `.env.example` to `.env` and add your key if you want to use Groq (`openai/gpt-oss-120b` by default):

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...
```

When `GROQ_API_KEY` is present, both the CLI and FastAPI backend default to `groq` (`--provider auto`) and automatically fall back per-agent to the offline `mock` provider on missing key, timeout, API error, or invalid JSON/schema.

### 3. Next.js Frontend

```bash
cd frontend
npm install
```

---

## Running

### CLI

```bash
python main.py --question "Does the treatment improve outcome_score?" --data data/sample_study.csv
```

Optional flags:
- `--topic "randomized controlled trial"` — custom arXiv search topic (preserves quoted phrases such as `"A/B testing"`).
- `--output report.md` — output Markdown path (default: `report.md`).
- `--provider auto|groq|mock` — LLM provider selection (default: `auto`).

### Web App (FastAPI + Next.js)

Start the backend on `127.0.0.1` with a single worker (required because there is no authentication and runs execute sequentially):

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, start the Next.js frontend:

```bash
cd frontend
npm run dev
```

Open `http://localhost:3000`. Next.js proxies `/api/*` requests to `http://127.0.0.1:8000/*`.

---

## Safeguards

- **Deterministic Statistics**: All *p*-values, confidence intervals, effect sizes, and Holm-Bonferroni corrections are computed by `pandas`, `SciPy`, and `statsmodels`—never by the LLM. Unverified numbers in LLM-generated report summaries are rejected.
- **Data Privacy**: Raw CSV rows and high-cardinality/free-text column values (`unique_count > 10`) are never sent to Groq—only sanitized schema and aggregate summaries (`sanitize_profile_for_llm`).
- **Per-Agent Fallback**: If Groq fails, times out, or returns invalid JSON/columns after one validation retry, that agent falls back to `MockLLMProvider` and the report records the exact fallback reason.
- **Citation Integrity**: Only papers returned verbatim by the arXiv API are listed, always labelled `"possibly related"`.
- **Upload & Concurrency Safety**: `POST /runs` accepts only `.csv` files up to 5 MB (checked in chunks, deleting partial files if exceeded), rejects header-only or unparseable CSVs, saves files under UUID names (`uploads/<run_id>.csv`), runs one pipeline at a time via `ThreadPoolExecutor(max_workers=1)`, sanitizes error responses, and marks unfinished runs `failed` on server restart.
- **Safe Report Rendering**: The frontend uses `react-markdown` without `rehype-raw`, so raw HTML is never rendered.

---

## Testing

All tests run offline (real network calls and `.env` loading are blocked in `tests/conftest.py`):

```bash
pytest -v
```

To verify the frontend TypeScript and production build:

```bash
cd frontend
npm run build
```

---

## Honest Limitations

- **No statistical assumption checks yet**: Normality, equal-variance, linearity, and independence assumptions are not automatically tested prior to running parametric tests (though Welch's *t*-test is used by default for two groups).
- **arXiv relevance is unverified**: Papers are retrieved via keyword matching on titles/abstracts, labelled `"possibly related"`, and are not screened for relevance or claimed to support the findings.
- **OpenAI and Anthropic providers are not implemented**: Only `groq` and the offline `mock` provider are implemented behind `LLMProvider`.
- **No authentication**: Designed strictly for local, single-user use bound to `127.0.0.1` with `--workers 1`.
