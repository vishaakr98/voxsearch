from __future__ import annotations

import logging
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException, Request
from langchain_core.language_models import BaseChatModel

from app.config import Settings, get_settings
from app.graphs.query_graph import build_query_graph
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.services.faiss_service import ContentIndex, load_index
from app.services.ingestion import rebuild_index

from app.services.job_service import JobStore
from app.services.llm_service import get_llm
from app.services.metadata_service import MetadataStore

logger = logging.getLogger(__name__)

SLUG = re.compile(r"[^a-z0-9]+")


def make_content_id(title: str) -> str:
    """A readable, unique directory-safe id.

    Readable because it becomes a path under faiss_store/ that a human may need to inspect;
    suffixed because two uploads of the same title must not overwrite each other.
    """
    slug = SLUG.sub("-", title.lower()).strip("-") or "content"
    return f"{slug[:48]}-{uuid.uuid4().hex[:8]}"


@dataclass
class Services:
    """Everything expensive, constructed once per process.

    The embedder is ~90 MB and Whisper ~140 MB; loading either per request would dominate
    latency. Indexes are cached per recording because reading one from disk on every question is
    wasted work when the file has not changed.
    """

    settings: Settings
    metadata: MetadataStore
    jobs: JobStore
    embedder: Embedder
    llm: BaseChatModel
    # No transcriber field: Whisper belongs to the job that needs it, not to the container. See
    # transcriber_for.
    _indexes: dict[str, ContentIndex] = field(default_factory=dict)
    _graph: object | None = None
    _graph_lock: threading.Lock = field(default_factory=threading.Lock)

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

    def transcriber_for(self, batch_size: int | None = None) -> WhisperTranscriber:
        """A transcriber belonging to one ingestion job.

        Per job rather than shared, for two reasons. Batched decoding keeps mutable state across
        calls, so two uploads running at once through a single instance would interleave it. And
        the batch size is a per-recording decision — precision for a reference work, throughput for a
        forty-hour series — which a process-wide instance cannot express.

        Loading the model costs about a second against jobs measured in minutes, and letting it go
        with the job is what keeps ~320 MB out of a process that may then only answer questions.
        """
        return WhisperTranscriber(batch_size=batch_size)

    @property
    def graph(self):
        """The compiled query graph, built once however many requests arrive together.

        The lock is not paranoia about a rare interleaving. Sync endpoints run in Starlette's
        threadpool, so two questions on a cold process genuinely do race here, and an unguarded
        `is None` test then assign lets both compile — after which one request answers from a
        graph that is not the cached one. Harmless today because the graph is stateless; not
        something to leave unguarded before Phase 6 attaches a checkpointer to it.
        """
        with self._graph_lock:
            if self._graph is None:
                self._graph = build_query_graph(
                    self.embedder, self.index_for, llm=self.llm, checkpointer=self._checkpointer()
                )
            return self._graph

    def _checkpointer(self):
        """A durable saver, or None when multi-turn is off.

        **Not `MemorySaver`.** It dies with the process, and process death is a documented failure
        mode here — `job_service.fail_orphaned` exists precisely because it happens. It is also not
        shared with the separate Streamlit process. A conversation that evaporates on restart is
        not memory.

        Written to its own database rather than `database_path`: `MetadataStore` opens short-lived
        connections with a 30s timeout and no WAL, so a long-lived checkpointer write transaction
        would make an ingestion write block for thirty seconds and then fail.

        Returns None when the flag is off, which is what keeps `thread_id` optional — a
        checkpointer makes it mandatory, and every existing caller invokes the graph without one.
        """
        if not self.settings.enable_multi_turn:
            return None
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
        except ImportError:
            logger.warning(
                "enable_multi_turn is on but langgraph-checkpoint-sqlite is not installed; "
                "answers will be single-turn"
            )
            return None
        self.settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        import sqlite3

        connection = sqlite3.connect(self.settings.checkpoint_path, check_same_thread=False)
        return SqliteSaver(connection)

    def index_for(self, content_id: str) -> ContentIndex:
        """Cached index lookup, falling back to a rebuild from stored chunks.

        A missing index file is recoverable rather than fatal because SQLite holds the chunk
        text — the cost is one round of embedding, not re-transcribing the audio.

        The cache is bounded and least-recently-used. It held every recording ever queried before, which
        is fine for a reader with three audiobooks and a leak for a library with two hundred: each
        entry keeps the vectors *and* every chunk's text resident.
        """
        index = self._indexes.pop(content_id, None)
        if index is not None:
            self._indexes[content_id] = index          # refresh recency
            return index

        directory = self.settings.faiss_store_dir / content_id
        try:
            index = load_index(directory)
        except (FileNotFoundError, ValueError):
            if not self.metadata.get_content(content_id):
                raise KeyError(content_id)
            index = rebuild_index(
                content_id, self.embedder, self.metadata, self.settings.faiss_store_dir
            )

        self._indexes[content_id] = index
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

    def invalidate(self, content_id: str) -> None:
        """Must be called after re-ingesting, or queries keep answering from the old index."""
        self._indexes.pop(content_id, None)

    def upload_dir_for(self, content_id: str) -> Path:
        return self.settings.upload_dir / content_id


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail="service is still starting")
    return services
