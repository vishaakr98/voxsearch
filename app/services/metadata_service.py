from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from app.nodes.chunking.chunk import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS books (
    book_id          TEXT PRIMARY KEY,
    title            TEXT NOT NULL,
    author           TEXT NOT NULL DEFAULT '',
    user_email       TEXT NOT NULL DEFAULT '',
    chapter_count    INTEGER NOT NULL DEFAULT 0,
    chunk_count      INTEGER NOT NULL DEFAULT 0,
    duration_seconds REAL NOT NULL DEFAULT 0,
    embedding_model  TEXT NOT NULL DEFAULT '',
    transcription_model TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    book_id     TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chapter_id  INTEGER NOT NULL,
    start_time  REAL NOT NULL,
    end_time    REAL NOT NULL,
    token_count INTEGER NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (book_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_by_chapter ON chunks(book_id, chapter_id);
"""


@dataclass(frozen=True)
class BookRecord:
    book_id: str
    title: str
    author: str
    user_email: str
    chapter_count: int
    chunk_count: int
    duration_seconds: float
    embedding_model: str
    transcription_model: str
    created_at: str


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MetadataStore:
    """SQLite store for books and chunks.

    SQLite is the source of truth and FAISS is derived from it: chunk text lives here, so a
    missing or corrupt index can be rebuilt by re-embedding rather than by re-transcribing the
    audio. That is the reason chunk text is stored twice.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.executescript(SCHEMA)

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

    def upsert_book(
        self,
        book_id: str,
        title: str,
        chunks: Sequence[Chunk],
        author: str = "",
        user_email: str = "",
        embedding_model: str = "",
        transcription_model: str = "",
    ) -> BookRecord:
        """Replaces a book and all its chunks atomically.

        Re-ingesting is a full replacement, never a merge: chunk indices define FAISS positions,
        so a partial update would desynchronise the index from the metadata and mis-map every
        result.
        """
        chapters = {chunk.chapter_id for chunk in chunks}
        duration = max((chunk.end_time for chunk in chunks), default=0.0)
        created = now()

        with self.connect() as connection:
            connection.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
            connection.execute(
                """INSERT INTO books (book_id, title, author, user_email, chapter_count,
                       chunk_count, duration_seconds, embedding_model, transcription_model,
                       created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(book_id) DO UPDATE SET
                       title=excluded.title, author=excluded.author,
                       user_email=excluded.user_email, chapter_count=excluded.chapter_count,
                       chunk_count=excluded.chunk_count,
                       duration_seconds=excluded.duration_seconds,
                       embedding_model=excluded.embedding_model,
                       transcription_model=excluded.transcription_model""",
                (
                    book_id, title, author, user_email, len(chapters), len(chunks),
                    duration, embedding_model, transcription_model, created,
                ),
            )
            connection.executemany(
                """INSERT INTO chunks (book_id, chunk_index, chapter_id, start_time, end_time,
                       token_count, text)
                   VALUES (?,?,?,?,?,?,?)""",
                [
                    (book_id, c.chunk_index, c.chapter_id, c.start_time, c.end_time,
                     c.token_count, c.text)
                    for c in chunks
                ],
            )
        return self.get_book(book_id)  # type: ignore[return-value]

    def get_book(self, book_id: str) -> BookRecord | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM books WHERE book_id = ?", (book_id,)
            ).fetchone()
        return BookRecord(**dict(row)) if row else None

    def list_books(self, user_email: str | None = None) -> list[BookRecord]:
        query = "SELECT * FROM books"
        params: tuple = ()
        if user_email:
            query += " WHERE user_email = ?"
            params = (user_email,)
        query += " ORDER BY created_at DESC, title"
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [BookRecord(**dict(row)) for row in rows]

    def get_chunks(self, book_id: str) -> list[Chunk]:
        """Chunks in index order, which is also FAISS position order."""
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT chunk_index, chapter_id, start_time, end_time, token_count, text
                   FROM chunks WHERE book_id = ? ORDER BY chunk_index""",
                (book_id,),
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

    def get_chapters(self, book_id: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT chapter_id, COUNT(*) AS chunk_count,
                          MIN(start_time) AS start_time, MAX(end_time) AS end_time
                   FROM chunks WHERE book_id = ?
                   GROUP BY chapter_id ORDER BY chapter_id""",
                (book_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_books(self) -> int:
        """A count, without reading every column of every row to take its length."""
        with self.connect() as connection:
            return int(connection.execute("SELECT count(*) FROM books").fetchone()[0])

    def chapters_by_book(self) -> dict[str, list[int]]:
        """Chapter ids for every book, in one query.

        The library-wide stats endpoint needs this for all books at once. Asking per book made it
        N+1; asking the FAISS index made it N index loads, which is worse still.
        """
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT book_id, chapter_id FROM chunks
                   GROUP BY book_id, chapter_id ORDER BY book_id, chapter_id"""
            ).fetchall()
        grouped: dict[str, list[int]] = {}
        for row in rows:
            grouped.setdefault(row["book_id"], []).append(row["chapter_id"])
        return grouped

    def delete_book(self, book_id: str) -> bool:
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM books WHERE book_id = ?", (book_id,))
            connection.execute("DELETE FROM chunks WHERE book_id = ?", (book_id,))
        return cursor.rowcount > 0
