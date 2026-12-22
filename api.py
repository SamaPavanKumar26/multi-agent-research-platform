"""FastAPI backend with SQLite persistence and sequential background execution."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile

from db import (
    DEFAULT_DB_PATH,
    create_run,
    get_run,
    init_db,
    list_runs,
    mark_unfinished_runs_failed,
    update_run,
)
from graph import run_research_pipeline

DEFAULT_UPLOAD_DIR = Path("uploads")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
CHUNK_SIZE_BYTES = 65536
ALLOWED_CONTENT_TYPES = frozenset(
    {
        "",
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "application/octet-stream",
    }
)


def _safe_error_message(exc: Exception) -> str:
    """Return a clean error message without tracebacks or filesystem paths."""
    if isinstance(exc, (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError)):
        return "Invalid or malformed CSV data."
    if isinstance(exc, (FileNotFoundError, OSError)):
        return "Uploaded dataset could not be accessed."
    if isinstance(exc, ValueError):
        return "Invalid analysis parameters or dataset columns."
    return f"Pipeline execution failed ({type(exc).__name__})."


def create_app(
    db_path: Path = DEFAULT_DB_PATH,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    executor: ThreadPoolExecutor | None = None

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        nonlocal executor
        upload_dir.mkdir(parents=True, exist_ok=True)
        init_db(db_path)
        mark_unfinished_runs_failed(db_path)
        # Single worker ensures strictly one pipeline runs at a time; others stay queued.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research-worker")
        try:
            yield
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    app = FastAPI(title="Multi-Agent Research Platform API", lifespan=lifespan)

    def _execute_run(
        run_id: str,
        question: str,
        topic: str | None,
        csv_path: str,
    ) -> None:
        update_run(db_path, run_id, status="running", current_agent="research_lead")
        try:
            final_state = run_research_pipeline(
                question=question,
                data_path=csv_path,
                output_path=None,  # Keep report only in SQLite; never write shared report.md
                literature_topic=topic,
                progress_callback=lambda agent: update_run(db_path, run_id, current_agent=agent),
            )
            update_run(
                db_path,
                run_id,
                status="completed",
                current_agent=None,
                report_markdown=final_state.get("report_markdown", ""),
                execution_log=final_state.get("execution_log", []),
                retry_count=int(final_state.get("retry_count", 0)),
                critic_approved=bool(final_state.get("critic_approved", False)),
            )
        except Exception as exc:
            # Keep current_agent so the UI can highlight which agent failed.
            update_run(
                db_path,
                run_id,
                status="failed",
                error=_safe_error_message(exc),
            )

    @app.post("/runs", status_code=202)
    async def submit_run(
        question: str = Form(...),
        topic: str | None = Form(None),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        clean_question = question.strip()
        if not clean_question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")

        filename = (file.filename or "").strip()
        if not filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

        content_type = (file.content_type or "").split(";")[0].strip().lower()
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=400, detail="Unsupported content type; only CSV files are accepted.")

        run_id = uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)
        # Never use the uploaded filename as a filesystem path
        dest_path = upload_dir / f"{run_id}.csv"

        total_bytes = 0
        try:
            with dest_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds maximum allowed size of {max_upload_bytes} bytes.",
                        )
                    out_f.write(chunk)
        except HTTPException:
            dest_path.unlink(missing_ok=True)
            raise
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Failed to read uploaded file.")
        finally:
            await file.close()

        if total_bytes == 0:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        try:
            df = pd.read_csv(dest_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Invalid or unreadable CSV file.")

        if df.empty or len(df.columns) == 0:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="CSV file contains no data rows (header-only or empty).",
            )

        clean_topic = topic.strip() if topic and topic.strip() else None
        run_record = create_run(
            db_path=db_path,
            run_id=run_id,
            question=clean_question,
            topic=clean_topic,
            csv_path=str(dest_path),
        )

        if executor is None:
            raise HTTPException(status_code=503, detail="Background worker is not initialized.")

        executor.submit(_execute_run, run_id, clean_question, clean_topic, str(dest_path))
        return {
            "run_id": run_record["run_id"],
            "status": run_record["status"],
            "current_agent": run_record["current_agent"],
        }

    @app.get("/runs")
    def get_all_runs() -> dict[str, list[dict[str, Any]]]:
        return {"runs": list_runs(db_path)}

    @app.get("/runs/{run_id}")
    def get_single_run(run_id: str) -> dict[str, Any]:
        run = get_run(db_path, run_id, include_report=False)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        return run

    @app.get("/runs/{run_id}/report")
    def get_run_report(run_id: str) -> Response:
        run = get_run(db_path, run_id, include_report=True)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found.")
        if run["status"] in ("queued", "running"):
            raise HTTPException(status_code=409, detail="Report is not ready; run is still in progress.")
        if run["status"] == "failed":
            raise HTTPException(
                status_code=409,
                detail=f"Report unavailable because run failed: {run['error'] or 'unknown error'}",
            )
        return Response(
            content=run.get("report_markdown") or "",
            media_type="text/markdown; charset=utf-8",
        )

    return app


app = create_app()
