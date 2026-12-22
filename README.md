# Multi-Agent Research Platform (Step 1: Backend)

A Python + LangGraph multi-agent research backend that ingests a CSV dataset and a research question, runs deterministic statistical analyses (`pandas`, `SciPy`, `statsmodels`), critiques results with a bounded retry loop, and outputs `report.md`.

## Architecture

- **Shared Typed State (`state.py`)**: Single `ResearchState` `TypedDict` passed through LangGraph.
- **Agents (`agents/`)**:
  1. `research_lead.py` — Frames the research objective and initializes state.
  2. `literature.py` — Returns an empty, clearly labelled placeholder (no invented citations).
  3. `data.py` — Loads the CSV and profiles columns, missingness, and summary stats.
  4. `hypothesis.py` — Formulates testable hypotheses grounded in the dataset schema.
  5. `experiment.py` — Executes statistical tests via `stats_engine.py`.
  6. `critic.py` — Reviews test validity and may send work back to `hypothesis` (max 2 retries).
  7. `report.py` — Compiles verified results into `report.md`.
- **Unified LLM Interface (`llm.py`)**: `LLMProvider` abstraction with an offline `MockLLMProvider` (no API keys required).
- **Statistical Engine (`stats_engine.py`)**: All statistics are computed with `pandas`, `scipy.stats`, and `statsmodels`—never by the LLM.

Flow:
`Research Lead -> Literature -> Data -> Hypothesis -> Experiment -> Critic -> Report`
(with `Critic -> Hypothesis` capped at 2 retries).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage (CLI)

```bash
python main.py --question "Does the treatment improve outcome_score?" --data data/sample_study.csv
```

This writes `report.md` in the current directory (override with `--output path/to/file.md`, or pass `--topic "..."` to customize the arXiv search).

## Usage (FastAPI + SQLite Backend)

Run the API server locally on `127.0.0.1` with a single worker (required since there is no authentication and runs execute sequentially):

```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

Endpoints:
- `POST /runs` — Multipart form (`file`, `question`, optional `topic`); returns `run_id` immediately (`202 Accepted`) and runs sequentially in the background.
- `GET /runs` — List all runs with `status` (`queued`, `running`, `completed`, `failed`) and `current_agent`.
- `GET /runs/{id}` — Inspect a single run's status, `current_agent`, and `execution_log`.
- `GET /runs/{id}/report` — Fetch the generated Markdown report once completed.

## Running Tests

```bash
pytest
```
