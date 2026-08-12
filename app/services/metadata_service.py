from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from app.nodes.chunking.chunk import Chunk

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS content (
    content_id          TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    author           TEXT NOT NULL DEFAULT '',
    user_email       TEXT NOT NULL DEFAULT '',
    chapter_count    INTEGER NOT NULL DEFAULT 0,
    chunk_count      INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0,
    embedding_model  TEXT NOT NULL DEFAULT '',
    transcription_model TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL,
    -- content_type is descriptive; progress_mode is operative — it alone decides filtering.
    -- Both default so that every row migrated from `books` reproduces today's behaviour exactly:
    -- an audiobook on a single cumulative timeline.
    content_type     TEXT NOT NULL DEFAULT 'audiobook',
    progress_mode    TEXT NOT NULL DEFAULT 'linear'
);

CREATE TABLE IF NOT EXISTS chunks (
    content_id     TEXT NOT NULL REFERENCES content(content_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chapter_id  INTEGER NOT NULL,
    start_time  REAL NOT NULL,
    end_time    REAL NOT NULL,
    token_count INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (content_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_by_chapter ON chunks(content_id, chapter_id);
"""


@dataclass(frozen=True)
class ContentRecord:
    content_id: str
    title: str
    author: str
    user_email: str
    chapter_count: int
    chunk_count: int
    duration_seconds: float
    embedding_model: str
    transcription_model: str
    created_at: str
    content_type: str = "audiobook"
    progress_mode: str = "linear"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def migrate_book_to_content(connection: sqlite3.Connection) -> bool:
    """Renames the `books` table and its `book_id` columns in place. Returns whether it ran.

    Runs before `SCHEMA`, because `CREATE TABLE IF NOT EXISTS content` on a database that still
    holds `books` would silently produce an *empty* second table beside the real data — every
    recording would vanish from the library with nothing raising.

    `ALTER TABLE ... RENAME` rather than copy-and-drop: SQLite rewrites the foreign key in `chunks`
    to follow the renamed parent, so the reference survives without touching a row. Idempotent by
    inspection rather than by a version table, which is proportionate for a two-table schema.

    See `rollback_content_to_book` below for the reverse. It is written first on purpose — a
    migration you cannot undo is a decision you cannot revisit, and this one runs automatically on
    the next process start.
    """
    tables = {row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if "books" not in tables or "content" in tables:
        return False

    logger.warning("migrating metadata: books -> content")
    connection.execute("ALTER TABLE books RENAME TO content")
    connection.execute("ALTER TABLE content RENAME COLUMN book_id TO content_id")
    connection.execute("ALTER TABLE chunks RENAME COLUMN book_id TO content_id")
    connection.execute("DROP INDEX IF EXISTS chunks_by_chapter")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS chunks_by_chapter ON chunks(content_id, chapter_id)"
    )
    add_progress_columns(connection)
    return True


def add_progress_columns(connection: sqlite3.Connection) -> bool:
    """Adds `content_type` and `progress_mode` to an existing table. Returns whether it ran.

    Separate from the rename because `CREATE TABLE IF NOT EXISTS` cannot add a column to a table
    that already exists — a database that was migrated before these columns landed would otherwise
    keep the old shape forever, and every read of `progress_mode` would raise.

    **Every existing row defaults to audiobook/linear**, which reproduces today's filtering
    byte-for-byte. That includes the two podcast recordings already in the library: they stay
    `linear` until deliberately reclassified, because reclassifying requires a re-ingest — the
    stored timestamps carry the old timeline convention and a mode flip would reinterpret all of
    them.
    """
    columns = {row[1] for row in connection.execute("PRAGMA table_info(content)")}
    if not columns or "progress_mode" in columns:
        return False
    connection.execute(
        "ALTER TABLE content ADD COLUMN content_type TEXT NOT NULL DEFAULT 'audiobook'"
    )
    connection.execute(
        "ALTER TABLE content ADD COLUMN progress_mode TEXT NOT NULL DEFAULT 'linear'"
    )
    return True


def rollback_content_to_book(connection: sqlite3.Connection) -> bool:
    """The reverse, for a downgrade. Not called by the application.

    Exists so the rename is revertable without hand-written SQL at the moment someone needs it
    most, and so the up-migration is testable against a genuine round trip rather than against an
    assertion that it looks right.
    """
    tables = {row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if "content" not in tables or "books" in tables:
        return False

    connection.execute("ALTER TABLE content RENAME TO books")
    connection.execute("ALTER TABLE books RENAME COLUMN content_id TO book_id")
    connection.execute("ALTER TABLE chunks RENAME COLUMN content_id TO book_id")
    connection.execute("DROP INDEX IF EXISTS chunks_by_chapter")
    connection.execute(
        "CREATE INDEX IF NOT EXISTS chunks_by_chapter ON chunks(book_id, chapter_id)"
    )
    return True


class MetadataStore:
    """SQLite store for content and chunks.

    SQLite is the source of truth and FAISS is derived from it: chunk text lives here, so a
    missing or corrupt index can be rebuilt by re-embedding rather than by re-transcribing the
    audio. That is the reason chunk text is stored twice.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            migrate_book_to_content(connection)
            connection.executescript(SCHEMA)
            add_progress_columns(connection)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per operation.

        SQLite connections are not safe to share across threads, and endpoints run in a
        threadpool — a single shared connection would be a latent data race.
        """
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def upsert_content(
        self,
        content_id: str,
        title: str,
        chunks: Sequence[Chunk],
        author: str = "",
        user_email: str = "",
        embedding_model: str = "",
        transcription_model: str = "",
    ) -> ContentRecord:
        """Replaces a recording and all its chunks atomically.

        Re-ingesting is a full replacement, never a merge: chunk indices define FAISS positions,
        so a partial update would desynchronise the index from the metadata and mis-map every
        result.
        """
        chapters = {chunk.chapter_id for chunk in chunks}
        duration = max((chunk.end_time for chunk in chunks), default=0.0)
        created = now()

        with self.connect() as connection:
            connection.execute("DELETE FROM chunks WHERE content_id = ?", (content_id,))
            connection.execute(
                """INSERT INTO content (content_id, title, author, user_email, chapter_count,
                       chunk_count, duration_seconds, embedding_model, transcription_model,
                       created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(content_id) DO UPDATE SET
                       title=excluded.title, author=excluded.author,
                       user_email=excluded.user_email, chapter_count=excluded.chapter_count,
                       chunk_count=excluded.chunk_count,
                       duration_seconds=excluded.duration_seconds,
                       embedding_model=excluded.embedding_model,
                       transcription_model=excluded.transcription_model""",
                (
                    content_id, title, author, user_email, len(chapters), len(chunks),
                    duration, embedding_model, transcription_model, created,
                ),
            )
            connection.executemany(
                """INSERT INTO chunks (content_id, chunk_index, chapter_id, start_time, end_time,
                       token_count, text)
                   VALUES (?,?,?,?,?,?,?)""",
                [
                    (content_id, c.chunk_index, c.chapter_id, c.start_time, c.end_time,
                     c.token_count, c.text)
                    for c in chunks
                ],
            )
        return self.get_content(content_id)  # type: ignore[return-value]

    def get_content(self, content_id: str) -> ContentRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM content WHERE content_id = ?", (content_id,)
            ).fetchone()
        return ContentRecord(**dict(row)) if row else None

    def list_content(self, user_email: str | None = None) -> list[ContentRecord]:
        query = "SELECT * FROM content"
        params: tuple = ()
        if user_email:
            query += " WHERE user_email = ?"
            params = (user_email,)
        query += " ORDER BY created_at DESC, title"
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [ContentRecord(**dict(row)) for row in rows]

    def get_chunks(self, content_id: str) -> list[Chunk]:
        """Chunks in index order, which is also FAISS position order."""
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT chunk_index, chapter_id, start_time, end_time, token_count, text
                   FROM chunks WHERE content_id = ? ORDER BY chunk_index""",
                (content_id,),
            ).fetchall()
        return [
            Chunk(
                text=row["text"],
                chapter_id=row["chapter_id"],
                start_time=row["start_time"],
                end_time=row["end_time"],
                token_count=row["token_count"],
                chunk_index=row["chunk_index"],
            )
            for row in rows
        ]

    def get_chapters(self, content_id: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT chapter_id, COUNT(*) AS chunk_count,
                          MIN(start_time) AS start_time, MAX(end_time) AS end_time
                   FROM chunks WHERE content_id = ?
                   GROUP BY chapter_id ORDER BY chapter_id""",
                (content_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_content(self) -> int:
        """A count, without reading every column of every row to take its length."""
        with self.connect() as connection:
            return int(connection.execute("SELECT count(*) FROM content").fetchone()[0])

    def chapters_by_content(self) -> dict[str, list[int]]:
        """Chapter ids for every recording, in one query.

        The library-wide stats endpoint needs this for all recordings at once. Asking per recording made it
        N+1; asking the FAISS index made it N index loads, which is worse still.
        """
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT content_id, chapter_id FROM chunks
                   GROUP BY content_id, chapter_id ORDER BY content_id, chapter_id"""
            ).fetchall()
        grouped: dict[str, list[int]] = {}
        for row in rows:
            grouped.setdefault(row["content_id"], []).append(row["chapter_id"])
        return grouped

    def delete_content(self, content_id: str) -> bool:
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM content WHERE content_id = ?", (content_id,))
            connection.execute("DELETE FROM chunks WHERE content_id = ?", (content_id,))
        return cursor.rowcount > 0
