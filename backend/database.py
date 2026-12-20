"""SQLite storage for research reports."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          TEXT PRIMARY KEY,
    question    TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    stage       TEXT,
    steps       TEXT NOT NULL DEFAULT '{}',
    title       TEXT,
    body        TEXT,
    sources     TEXT NOT NULL DEFAULT '[]',
    model       TEXT,
    error       TEXT,
    created_at  TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS reports_created_at ON reports (created_at);
"""


@contextmanager
def _connect():
    path = Path(os.getenv("DATABASE_PATH") or "data/research.db")
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:  # commits on success, rolls back on error
            yield connection
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db() -> None:
    """Create the table and close off runs that a restart interrupted."""
    with _connect() as db:
        db.executescript(SCHEMA)
        db.execute(
            "UPDATE reports SET status = 'failed', finished_at = ?, "
            "error = 'The server restarted before this research finished. Start it again.' "
            "WHERE status = 'running'",
            (_now(),),
        )


def is_healthy() -> bool:
    try:
        with _connect() as db:
            db.execute("SELECT 1 FROM reports LIMIT 1")
        return True
    except (sqlite3.Error, OSError):
        return False


def create_report(question: str, first_stage: str) -> str:
    report_id = uuid.uuid4().hex
    with _connect() as db:
        db.execute(
            "INSERT INTO reports (id, question, status, stage, created_at) VALUES (?, ?, 'running', ?, ?)",
            (report_id, question, first_stage, _now()),
        )
    return report_id


def update_progress(report_id: str, stage: str, steps: dict[str, str]) -> None:
    """Record the stage now running and a short note for each finished stage."""
    with _connect() as db:
        db.execute(
            "UPDATE reports SET stage = ?, steps = ? WHERE id = ?",
            (stage, json.dumps(steps), report_id),
        )


def complete_report(report_id: str, title: str, body: str, sources: list[dict], model: str) -> None:
    with _connect() as db:
        db.execute(
            "UPDATE reports SET status = 'completed', title = ?, body = ?, sources = ?, model = ?, "
            "finished_at = ? WHERE id = ?",
            (title, body, json.dumps(sources), model, _now(), report_id),
        )


def fail_report(report_id: str, error: str) -> None:
    with _connect() as db:
        db.execute(
            "UPDATE reports SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
            (error, _now(), report_id),
        )


def count_running() -> int:
    with _connect() as db:
        return db.execute("SELECT COUNT(*) FROM reports WHERE status = 'running'").fetchone()[0]


def get_report(report_id: str) -> dict | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    if row is None:
        return None
    return {**dict(row), "steps": json.loads(row["steps"]), "sources": json.loads(row["sources"])}


def list_reports(limit: int = 50) -> list[dict]:
    """Saved and in-progress reports, newest first. Failed runs are left out."""
    with _connect() as db:
        rows = db.execute(
            "SELECT id, question, status, title, created_at FROM reports "
            "WHERE status != 'failed' ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
