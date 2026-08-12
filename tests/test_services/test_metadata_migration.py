"""The book -> content rename is a schema migration, not a text edit.

Four recordings already exist in the live database. Getting this wrong does not raise — the
failure mode is `CREATE TABLE IF NOT EXISTS content` quietly building an *empty* second table
beside the real one, after which the library appears empty and nothing in the logs says why.
So the up-migration runs before the schema, and it is tested against a genuine round trip rather
than against an assertion that it looks correct.
"""

import sqlite3

import pytest

from app.services.job_service import JobStore
from app.services.metadata_service import (
    MetadataStore,
    migrate_book_to_content,
    rollback_content_to_book,
)

PRE_RENAME_SCHEMA = """
CREATE TABLE books (
    book_id TEXT PRIMARY KEY, title TEXT NOT NULL, author TEXT NOT NULL DEFAULT '',
    user_email TEXT NOT NULL DEFAULT '', chapter_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0, duration_seconds REAL NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL DEFAULT '', transcription_model TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL);
CREATE TABLE chunks (
    book_id TEXT NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL, chapter_id INTEGER NOT NULL, start_time REAL NOT NULL,
    end_time REAL NOT NULL, token_count INTEGER NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (book_id, chunk_index));
CREATE INDEX chunks_by_chapter ON chunks(book_id, chapter_id);
"""


@pytest.fixture
def old_database(tmp_path):
    path = tmp_path / "voxsearch.db"
    connection = sqlite3.connect(path)
    connection.executescript(PRE_RENAME_SCHEMA)
    connection.execute(
        "INSERT INTO books VALUES ('kessel','The Lighthouse','A','r@e.com',3,7,274.0,'m','w','now')"
    )
    connection.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
        [("kessel", 0, 1, 0.0, 12.0, 64, "the keeper trimmed the wick"),
         ("kessel", 1, 2, 12.0, 24.0, 64, "the ship struck the shoal")],
    )
    connection.commit()
    connection.close()
    return path


def test_an_existing_library_survives_the_rename(old_database):
    store = MetadataStore(old_database)

    record = store.get_content("kessel")
    assert record is not None, "the recording must not vanish"
    assert record.content_id == "kessel"
    assert record.title == "The Lighthouse"
    assert len(store.get_chunks("kessel")) == 2
    assert [r.content_id for r in store.list_content()] == ["kessel"]


def test_the_old_table_is_gone_rather_than_shadowed(old_database):
    """The failure this guards is silent: an empty `content` table beside a populated `books` one
    reads as an empty library, with the data still there and unreachable."""
    store = MetadataStore(old_database)
    with store.connect() as connection:
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    assert "content" in tables
    assert "books" not in tables


def test_the_migration_is_idempotent(old_database):
    MetadataStore(old_database)
    store = MetadataStore(old_database)
    with store.connect() as connection:
        assert migrate_book_to_content(connection) is False
    assert store.get_content("kessel") is not None


def test_it_round_trips_back(old_database):
    """A migration you cannot undo is a decision you cannot revisit — and this one runs
    automatically on the next process start."""
    store = MetadataStore(old_database)
    with store.connect() as connection:
        assert rollback_content_to_book(connection) is True
        rows = connection.execute("SELECT book_id, title FROM books").fetchall()
        assert [tuple(row) for row in rows] == [("kessel", "The Lighthouse")]
        assert connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2

    # And forward again, so the two directions genuinely compose.
    assert MetadataStore(old_database).get_content("kessel").title == "The Lighthouse"


def test_a_fresh_database_needs_no_migration(tmp_path):
    store = MetadataStore(tmp_path / "new.db")
    with store.connect() as connection:
        assert migrate_book_to_content(connection) is False


def test_the_jobs_table_migrates_too(tmp_path):
    path = tmp_path / "jobs.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """CREATE TABLE jobs (job_id TEXT PRIMARY KEY, book_id TEXT NOT NULL,
           title TEXT NOT NULL DEFAULT '', user_email TEXT NOT NULL DEFAULT '',
           status TEXT NOT NULL, stage TEXT NOT NULL DEFAULT 'queued',
           detail TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',
           created_at TEXT NOT NULL, updated_at TEXT NOT NULL);"""
    )
    connection.execute(
        "INSERT INTO jobs VALUES ('j1','kessel','T','r@e.com','complete','done','','','n','n')"
    )
    connection.commit()
    connection.close()

    store = JobStore(path)
    job = store.get("j1")
    assert job is not None and job.content_id == "kessel"


def test_migrated_rows_default_to_audiobook_and_linear(old_database):
    """Non-negotiable: the migration must not change any existing recording's filtering.

    That includes the two podcast recordings already in this library. They stay `linear` until
    deliberately reclassified, because reclassifying requires a re-ingest — the stored timestamps
    carry the old cumulative timeline, and a mode flip would reinterpret every one of them.
    """
    store = MetadataStore(old_database)
    record = store.get_content("kessel")

    assert record.content_type == "audiobook"
    assert record.progress_mode == "linear"


def test_adding_the_columns_is_idempotent(old_database):
    from app.services.metadata_service import add_progress_columns

    MetadataStore(old_database)
    store = MetadataStore(old_database)
    with store.connect() as connection:
        assert add_progress_columns(connection) is False
