"""SQLite persistence for research runs (one connection per operation, thread-safe)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("research.db")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create the runs table if it does not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    topic TEXT,
                    csv_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_agent TEXT,
                    error TEXT,
                    report_markdown TEXT,
                    execution_log TEXT NOT NULL DEFAULT '[]',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    critic_approved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
    finally:
        conn.close()


def mark_unfinished_runs_failed(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Mark any queued or running runs as failed on server restart."""
    now = _utc_now()
    conn = _connect(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                UPDATE runs
                SET status = 'failed',
                    current_agent = NULL,
                    error = 'Server restarted before run completed.',
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            return int(cur.rowcount)
    finally:
        conn.close()


def create_run(
    db_path: Path,
    run_id: str,
    question: str,
    topic: str | None,
    csv_path: str,
) -> dict[str, Any]:
    """Insert a new queued run and return its record."""
    now = _utc_now()
    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, question, topic, csv_path, status, current_agent,
                    error, report_markdown, execution_log, retry_count,
                    critic_approved, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'queued', NULL, NULL, NULL, '[]', 0, 0, ?, ?)
                """,
                (run_id, question, topic, csv_path, now, now),
            )
    finally:
        conn.close()
    return get_run(db_path, run_id)  # type: ignore[return-value]


def update_run(db_path: Path, run_id: str, **fields: Any) -> None:
    """Update allowed fields on a run record."""
    allowed = {
        "status",
        "current_agent",
        "error",
        "report_markdown",
        "execution_log",
        "retry_count",
        "critic_approved",
    }
    updates: dict[str, Any] = {}
    for key, val in fields.items():
        if key not in allowed:
            continue
        if key == "execution_log" and isinstance(val, list):
            updates[key] = json.dumps(val)
        elif key == "critic_approved" and isinstance(val, bool):
            updates[key] = int(val)
        else:
            updates[key] = val

    if not updates:
        return

    updates["updated_at"] = _utc_now()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [run_id]

    conn = _connect(db_path)
    try:
        with conn:
            conn.execute(f"UPDATE runs SET {set_clause} WHERE run_id = ?", values)
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row, include_report: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "run_id": row["run_id"],
        "question": row["question"],
        "topic": row["topic"],
        "status": row["status"],
        "current_agent": row["current_agent"],
        "error": row["error"],
        "execution_log": json.loads(row["execution_log"] or "[]"),
        "retry_count": row["retry_count"],
        "critic_approved": bool(row["critic_approved"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if include_report:
        data["report_markdown"] = row["report_markdown"]
    return data


def get_run(
    db_path: Path,
    run_id: str,
    include_report: bool = False,
) -> dict[str, Any] | None:
    """Fetch a single run by ID (never exposing internal csv_path)."""
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_dict(row, include_report=include_report) if row else None
    finally:
        conn.close()


def list_runs(db_path: Path) -> list[dict[str, Any]]:
    """List all runs ordered newest first."""
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [_row_to_dict(r, include_report=False) for r in rows]
    finally:
        conn.close()
