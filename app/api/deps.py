from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException, Request

from app.config import Settings, get_settings
from app.graphs.query_graph import build_query_graph
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.services.faiss_service import BookIndex, load_index
from app.services.ingestion import rebuild_index

logger = logging.getLogger(__name__)
from app.services.job_service import JobStore
from app.services.llm_service import LLM, get_llm
from app.services.metadata_service import MetadataStore

SLUG = re.compile(r"[^a-z0-9]+")


def make_book_id(title: str) -> str:
    """A readable, unique directory-safe id.

    Readable because it becomes a path under faiss_store/ that a human may need to inspect;
    suffixed because two uploads of the same title must not overwrite each other.
    """
    slug = SLUG.sub("-", title.lower()).strip("-") or "book"
    return f"{slug[:48]}-{uuid.uuid4().hex[:8]}"


@dataclass
class Services:
    """Everything expensive, constructed once per process.

    The embedder is ~90 MB and Whisper ~140 MB; loading either per request would dominate
    latency. Indexes are cached per book because reading one from disk on every question is
    wasted work when the file has not changed.
    """

    settings: Settings
    metadata: MetadataStore
    jobs: JobStore
    embedder: Embedder
    llm: LLM
    _transcriber: WhisperTranscriber | None = None
    _indexes: dict[str, BookIndex] = field(default_factory=dict)
    _graph: object | None = None

    @classmethod
    def create(cls, settings: Settings | None = None) -> "Services":
        settings = settings or get_settings()
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        settings.faiss_store_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            settings=settings,
            metadata=MetadataStore(settings.database_path),
            jobs=JobStore(settings.database_path),
            embedder=Embedder(),
            llm=get_llm(),
        )

    @property
    def transcriber(self) -> WhisperTranscriber:
        """Created lazily: a deployment that only answers questions never pays for Whisper."""
        if self._transcriber is None:
            self._transcriber = WhisperTranscriber()
        return self._transcriber

    @property
    def graph(self):
        if self._graph is None:
            self._graph = build_query_graph(self.embedder, self.index_for, llm=self.llm)
        return self._graph

    def index_for(self, book_id: str) -> BookIndex:
        """Cached index lookup, falling back to a rebuild from stored chunks.

        A missing index file is recoverable rather than fatal because SQLite holds the chunk
        text — the cost is one round of embedding, not re-transcribing the audio.

        The cache is bounded and least-recently-used. It held every book ever queried before, which
        is fine for a reader with three audiobooks and a leak for a library with two hundred: each
        entry keeps the vectors *and* every chunk's text resident.
        """
        index = self._indexes.pop(book_id, None)
        if index is not None:
            self._indexes[book_id] = index          # refresh recency
            return index

        directory = self.settings.faiss_store_dir / book_id
        try:
            index = load_index(directory)
        except (FileNotFoundError, ValueError):
            if not self.metadata.get_book(book_id):
                raise KeyError(book_id)
            index = rebuild_index(
                book_id, self.embedder, self.metadata, self.settings.faiss_store_dir
            )

        self._indexes[book_id] = index
        while len(self._indexes) > self.settings.index_cache_size:
            self._indexes.pop(next(iter(self._indexes)))
        return index

    def warm(self) -> None:
        """Pays the first-call costs of both models at startup rather than on a user's query."""
        try:
            self.embedder.encode(["warm"])
        except Exception:  # noqa: BLE001 - a warm-up must never stop the service starting
            logger.warning("embedder warm-up failed", exc_info=True)
        warm = getattr(self.llm, "warm", None)
        if warm is not None:
            warm()

    def release_transcriber(self) -> None:
        """Drops Whisper once ingestion is done.

        The model is ~320 MB and is never needed again by a deployment that ingests a book and
        then only answers questions about it. It reloads in about a second on the next upload.
        """
        self._transcriber = None

    def invalidate(self, book_id: str) -> None:
        """Must be called after re-ingesting, or queries keep answering from the old index."""
        self._indexes.pop(book_id, None)

    def upload_dir_for(self, book_id: str) -> Path:
        return self.settings.upload_dir / book_id


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail="service is still starting")
    return services
