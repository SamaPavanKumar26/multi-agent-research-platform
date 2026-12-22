"""Offline tests for the FastAPI + SQLite backend."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import create_app
from arxiv_client import search_arxiv
from db import create_run, init_db


FIXTURE_XML = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text(encoding="utf-8")
SAMPLE_CSV_BYTES = Path("data/sample_study.csv").read_bytes()


@pytest.fixture(autouse=True)
def mock_arxiv_for_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agents.literature.search_arxiv",
        lambda q, **kw: search_arxiv(
            q,
            cache_dir=tmp_path / "arxiv_cache",
            min_interval_sec=0,
            fetch_fn=lambda u, t: FIXTURE_XML,
        ),
    )


def _wait_for_terminal_status(client: TestClient, run_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.02)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout}s")


def test_api_run_lifecycle_does_not_write_shared_report_md(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    app = create_app(db_path=tmp_path / "test.db", upload_dir=tmp_path / "uploads")

    with TestClient(app) as client:
        resp = client.post(
            "/runs",
            data={"question": "Does treatment improve outcome_score?", "topic": "A/B testing"},
            files={"file": ("../../evil_name.csv", SAMPLE_CSV_BYTES, "text/csv")},
        )
        assert resp.status_code == 202
        body = resp.json()
        run_id = body["run_id"]
        assert body["status"] == "queued"

        # Path traversal filename must NEVER be used; saved strictly as <run_id>.csv
        assert (tmp_path / "uploads" / f"{run_id}.csv").exists()
        assert not (tmp_path / "evil_name.csv").exists()

        final = _wait_for_terminal_status(client, run_id)
        assert final["status"] == "completed"
        assert final["current_agent"] is None
        assert final["execution_log"][-1] == "report"

        # API runs must NOT write shared report.md
        assert not (tmp_path / "report.md").exists()

        list_resp = client.get("/runs")
        assert list_resp.status_code == 200
        assert len(list_resp.json()["runs"]) == 1

        report_resp = client.get(f"/runs/{run_id}/report")
        assert report_resp.status_code == 200
        assert "text/markdown" in report_resp.headers["content-type"]
        assert "# Multi-Agent Research Report" in report_resp.text


def test_sequential_execution_keeps_second_run_queued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_started = threading.Event()
    release_first = threading.Event()
    active_lock = threading.Lock()
    state_tracker = {"active": 0, "max_active": 0, "calls": 0}

    def fake_pipeline(question, data_path, output_path=None, literature_topic=None, progress_callback=None):
        with active_lock:
            state_tracker["active"] += 1
            state_tracker["max_active"] = max(state_tracker["max_active"], state_tracker["active"])
            call_num = state_tracker["calls"]
            state_tracker["calls"] += 1
        try:
            if progress_callback:
                progress_callback("experiment")
            if call_num == 0:
                first_started.set()
                release_first.wait(timeout=5.0)
            return {
                "report_markdown": f"# Report for {question}",
                "execution_log": ["research_lead", "report"],
                "retry_count": 0,
                "critic_approved": True,
            }
        finally:
            with active_lock:
                state_tracker["active"] -= 1

    monkeypatch.setattr("api.run_research_pipeline", fake_pipeline)
    app = create_app(db_path=tmp_path / "seq.db", upload_dir=tmp_path / "uploads")

    with TestClient(app) as client:
        r1 = client.post(
            "/runs",
            data={"question": "First question"},
            files={"file": ("a.csv", SAMPLE_CSV_BYTES, "text/csv")},
        ).json()["run_id"]
        assert first_started.wait(timeout=3.0)

        r2 = client.post(
            "/runs",
            data={"question": "Second question"},
            files={"file": ("b.csv", SAMPLE_CSV_BYTES, "text/csv")},
        ).json()["run_id"]

        # While r1 is running, r2 must remain queued and report must return 409
        r1_state = client.get(f"/runs/{r1}").json()
        r2_state = client.get(f"/runs/{r2}").json()
        assert r1_state["status"] == "running"
        assert r1_state["current_agent"] == "experiment"
        assert r2_state["status"] == "queued"
        assert client.get(f"/runs/{r2}/report").status_code == 409

        release_first.set()
        assert _wait_for_terminal_status(client, r1)["status"] == "completed"
        assert _wait_for_terminal_status(client, r2)["status"] == "completed"
        assert state_tracker["max_active"] == 1


def test_upload_validation_size_limit_and_broken_or_header_only_csv(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    app = create_app(db_path=tmp_path / "val.db", upload_dir=upload_dir, max_upload_bytes=120)

    with TestClient(app) as client:
        # 1. Non-CSV extension rejected
        bad_ext = client.post(
            "/runs",
            data={"question": "Q"},
            files={"file": ("notes.txt", b"a,b\n1,2\n", "text/plain")},
        )
        assert bad_ext.status_code == 400

        # 2. Oversized upload rejected with 413 and partial file deleted
        too_big = client.post(
            "/runs",
            data={"question": "Q"},
            files={"file": ("big.csv", b"col1,col2\n" + b"1,2\n" * 100, "text/csv")},
        )
        assert too_big.status_code == 413
        assert list(upload_dir.glob("*.csv")) == []

        # 3. Header-only CSV gives clear 400 error
        header_only = client.post(
            "/runs",
            data={"question": "Q"},
            files={"file": ("header.csv", b"col1,col2\n", "text/csv")},
        )
        assert header_only.status_code == 400
        assert "no data rows" in header_only.json()["detail"].lower()

        # 4. Broken/unparseable CSV gives clear 400 error
        broken_csv = client.post(
            "/runs",
            data={"question": "Q"},
            files={"file": ("broken.csv", b"\xff\xfe\x00\x00", "text/csv")},
        )
        assert broken_csv.status_code == 400
        assert list(upload_dir.glob("*.csv")) == []


def test_pipeline_exception_marks_run_failed_without_leaking_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def crashing_pipeline(*args, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb("experiment")
        raise RuntimeError("/secret/internal/path/data.csv crashed with traceback")

    monkeypatch.setattr("api.run_research_pipeline", crashing_pipeline)
    app = create_app(db_path=tmp_path / "err.db", upload_dir=tmp_path / "uploads")

    with TestClient(app) as client:
        run_id = client.post(
            "/runs",
            data={"question": "Will crash"},
            files={"file": ("ok.csv", SAMPLE_CSV_BYTES, "text/csv")},
        ).json()["run_id"]

        final = _wait_for_terminal_status(client, run_id)
        assert final["status"] == "failed"
        assert final["current_agent"] == "experiment"
        assert "/secret/internal/path" not in final["error"]
        assert "RuntimeError" in final["error"]
        assert client.get(f"/runs/{run_id}/report").status_code == 409


def test_unfinished_runs_marked_failed_on_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"
    init_db(db_path)
    create_run(db_path, "old_queued", "Q1", None, "uploads/q.csv")
    create_run(db_path, "old_running", "Q2", None, "uploads/r.csv")
    from db import update_run

    update_run(db_path, "old_running", status="running", current_agent="experiment")

    app = create_app(db_path=db_path, upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        q_run = client.get("/runs/old_queued").json()
        r_run = client.get("/runs/old_running").json()
        assert q_run["status"] == "failed"
        assert r_run["status"] == "failed"
        assert r_run["current_agent"] == "experiment"
        assert "restarted" in q_run["error"].lower()
        assert client.get("/runs/does_not_exist").status_code == 404
