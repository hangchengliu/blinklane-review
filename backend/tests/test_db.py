from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.app.db import SQLITE_TIMEOUT_SECONDS, connect, init_db


def test_connection_uses_timeout_and_closes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))

    with connect() as conn:
        held = conn
        timeout_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert timeout_ms == int(SQLITE_TIMEOUT_SECONDS * 1000)
        assert str(journal).lower() == "wal"

    with pytest.raises(sqlite3.ProgrammingError):
        held.execute("SELECT 1")


def test_migrate_collapses_duplicate_active_jobs(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BLINKLANE_DATA_DIR", str(tmp_path / "data"))
    init_db()
    now = "2026-05-25T18:30:02+00:00"
    with connect() as conn:
        conn.execute("DROP INDEX IF EXISTS idx_analysis_jobs_one_active_per_session")
        conn.execute(
            "INSERT INTO sessions (id, folder_path, created_at) VALUES ('sess', '/tmp/demo', ?)",
            (now,),
        )
        for job_id in ("job-a", "job-b"):
            conn.execute(
                """
                INSERT INTO analysis_jobs (
                  id, session_id, status, progress, message, model_name,
                  sample_rate_fps, created_at, updated_at
                ) VALUES (?, 'sess', 'running', 0.2, 'busy', 'yolo26s.pt', 5, ?, ?)
                """,
                (job_id, now, now),
            )

    init_db()
    with connect() as conn:
        rows = conn.execute("SELECT id, status FROM analysis_jobs ORDER BY id").fetchall()
    statuses = {row["id"]: row["status"] for row in rows}
    assert sorted(statuses.values()) == ["failed", "running"]
