from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.config import get_settings
from app.graphs.ingestion_graph import build_ingestion_graph, ingestion_config
from app.nodes.chunking.chunk import Chunk
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.services import tracing
from app.services.faiss_service import ContentIndex, build_index, save_index
from app.services.metadata_service import MetadataStore

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, str], None]


class IngestionError(RuntimeError):
    pass


@dataclass
class IngestionResult:
    content_id: str
    chunk_count: int
    chapter_count: int
    duration_seconds: float
    transcription_model: str
    warnings: list[str] = field(default_factory=list)


def ingest_content(
    audio_paths: Sequence[str | Path],
    content_id: str,
    title: str,
    embedder: Embedder,
    transcriber: WhisperTranscriber,
    metadata: MetadataStore,
    index_dir: Path,
    author: str = "",
    user_email: str = "",
    on_stage: StageCallback | None = None,
    transcript_dir: Path | None = None,
) -> IngestionResult:
    """Audio files to a searchable, persisted recording.

    A thin wrapper over `app/graphs/ingestion_graph.py` since Phase 8 step 2. The signature and
    the `IngestionError` contract are unchanged, so `routes.py` and its stub tests are untouched.

    The docstring this replaces argued that a graph earns its ceremony through conditional routing
    and loops, and that this path was linear. That was right on its own terms and wrong about the
    terms: what the graph buys is **per-file failure isolation** — one bad file used to re-raise
    out of `future.result()` and discard every transcript already produced — and per-stage
    testability for what had been the least-tested module in the app.

    A halt still raises, and that is deliberate: nothing was indexed, so the job genuinely did
    fail. What changed is that the failure no longer destroys the work. Every file that decoded
    successfully is in the transcript cache, so re-running this re-decodes only what failed.
    """
    report = on_stage or (lambda stage, detail: None)
    # Passed in beside index_dir rather than read from the global settings, so a caller holding
    # test-scoped settings writes its transcripts where it writes everything else. Reading the
    # process-wide default here would have the suite caching into the repo's own data/.
    transcript_dir = transcript_dir or get_settings().transcript_cache_dir
    paths = [Path(p) for p in audio_paths]
    if not paths:
        raise IngestionError("no audio files supplied")

    graph = build_ingestion_graph(embedder, transcriber, metadata, report)

    # Traced as one run per recording. No model calls here, but the stage that dominates the wall clock
    # is transcription and its throughput varies with how hard the machine has been working —
    # which a trace shows per ingestion, where the benchmark harness only shows it on demand.
    with tracing.span(
        f"ingest:{content_id}",
        files=len(paths),
        batch_size=getattr(transcriber, "batch_size", 0),
        transcription_model=getattr(transcriber, "transcript_model", ""),
    ):
        final = graph.invoke(
            {
                "content_id": content_id,
                "title": title,
                "author": author,
                "user_email": user_email,
                "audio_paths": [str(path) for path in paths],
                "index_dir": str(index_dir),
                "transcript_dir": str(transcript_dir),
                "transcript_model": getattr(transcriber, "transcript_model", ""),
                "transcribed": [],
                "failed_files": [],
                "warnings": [],
            },
            config=ingestion_config(),
        )

    if final.get("halted") or final.get("failed_files"):
        # Nothing was indexed, so this genuinely failed and the caller must hear so. The message
        # names the files rather than the exception, because the actionable fact is which files to
        # retry — and the retry is cheap now, since everything that decoded is cached.
        reasons = "; ".join(
            f"{Path(item['path']).name or 'ingestion'}: {item['error']}"
            for item in final.get("failed_files", [])
        )
        raise IngestionError(f"ingestion halted without indexing — {reasons}")

    return IngestionResult(
        content_id=content_id,
        chunk_count=final["chunk_count"],
        chapter_count=final["chapter_count"],
        duration_seconds=final["duration_seconds"],
        transcription_model=final["transcript_model"],
        warnings=final.get("warnings") or [],
    )


def rebuild_index(content_id: str, embedder: Embedder, metadata: MetadataStore, index_dir: Path) -> ContentIndex:
    """Rebuilds a FAISS index from stored chunks.

    Possible because SQLite holds chunk text, so recovering a lost or corrupt index costs one
    round of embedding rather than re-transcribing hours of audio.
    """
    chunks = metadata.get_chunks(content_id)
    if not chunks:
        raise IngestionError(f"no chunks stored for content {content_id!r}")
    index = build_index(chunks, embedder.encode_chunks(chunks), embedder.model_name)
    save_index(index, index_dir / content_id)
    return index
