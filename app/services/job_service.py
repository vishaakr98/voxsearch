from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

QUEUED = "queued"
RUNNING = "running"
COMPLETE = "complete"
FAILED = "failed"

TERMINAL = {COMPLETE, FAILED}

# Ordered so a stage name can be turned into rough progress without a separate counter.
STAGES = ("queued", "transcribing", "validating", "chunking", "embedding", "indexing", "done")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id     TEXT PRIMARY KEY,
    content_id    TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    user_email TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL,
    stage      TEXT NOT NULL DEFAULT 'queued',
    detail     TEXT NOT NULL DEFAULT '',
    error      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS jobs_by_user ON jobs(user_email, created_at);
"""


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    content_id: str
    title: str
    user_email: str
    status: str
    stage: str
    detail: str
    error: str
    created_at: str
    updated_at: str

    @property
    def progress(self) -> float:
        """Fraction complete, derived from the stage rather than tracked separately.

        Coarse by design: real progress would need per-file transcription callbacks, and a
        stage name is enough for a user to see the job is moving.
        """
        if self.status == COMPLETE:
            return 1.0
        if self.stage not in STAGES:
            return 0.0
        return STAGES.index(self.stage) / (len(STAGES) - 1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobStore:
    @staticmethod
    def _migrate(connection) -> None:
        """`jobs.book_id` -> `content_id`. Same reasoning as the metadata store's migration.

        Separate from it because the two stores share a file but not a schema, and a job row is
        disposable — a failure here costs a job history, not a library.
        """
        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
        if "book_id" in columns and "content_id" not in columns:
            connection.execute("ALTER TABLE jobs RENAME COLUMN book_id TO content_id")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            self._migrate(connection)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def create(self, content_id: str, title: str = "", user_email: str = "") -> JobRecord:
        job_id = uuid.uuid4().hex
        timestamp = now()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO jobs (job_id, content_id, title, user_email, status, stage,
                       created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (job_id, content_id, title, user_email, QUEUED, "queued", timestamp, timestamp),
            )
        return self.get(job_id)  # type: ignore[return-value]

    def advance(self, job_id: str, stage: str, detail: str = "") -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE jobs SET status=?, stage=?, detail=?, updated_at=? WHERE job_id=?",
                (RUNNING, stage, detail, now(), job_id),
            )

    def complete(self, job_id: str, detail: str = "") -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE jobs SET status=?, stage=?, detail=?, updated_at=? WHERE job_id=?",
                (COMPLETE, "done", detail, now(), job_id),
            )

    def fail(self, job_id: str, error: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE jobs SET status=?, error=?, updated_at=? WHERE job_id=?",
                (FAILED, error[:2000], now(), job_id),
            )

    def get(self, job_id: str) -> JobRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return JobRecord(**dict(row)) if row else None

    def list_for_user(self, user_email: str) -> list[JobRecord]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs WHERE user_email = ? ORDER BY created_at DESC",
                (user_email,),
            ).fetchall()
        return [JobRecord(**dict(row)) for row in rows]

    def fail_orphaned(self) -> int:
        """Marks jobs left running by a previous process as failed.

        Background tasks live in the API process, so a restart kills them silently and the row
        would otherwise report "running" forever. Called at startup: any job still running
        cannot be, because nothing is executing it.
        """
        with self.connect() as connection:
            cursor = connection.execute(
                """UPDATE jobs SET status=?, error=?, updated_at=?
                   WHERE status IN (?,?)""",
                (
                    FAILED,
                    "interrupted by a service restart; re-submit the upload",
                    now(),
                    QUEUED,
                    RUNNING,
                ),
            )
        return cursor.rowcount
