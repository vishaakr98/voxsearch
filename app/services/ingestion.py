from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from app.nodes.chunking.chapter_detect import BookPart, assemble_book, detect_chapters
from app.nodes.chunking.chunk import Chunk, Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.nodes.transcription.validate import QualityReport, assess
from app.services.faiss_service import BookIndex, build_index, save_index
from app.services.metadata_service import MetadataStore

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, str], None]


class IngestionError(RuntimeError):
    pass


@dataclass
class IngestionResult:
    book_id: str
    chunk_count: int
    chapter_count: int
    duration_seconds: float
    transcription_model: str
    warnings: list[str] = field(default_factory=list)


def ingest_book(
    audio_paths: Sequence[str | Path],
    book_id: str,
    title: str,
    embedder: Embedder,
    transcriber: WhisperTranscriber,
    metadata: MetadataStore,
    index_dir: Path,
    author: str = "",
    user_email: str = "",
    on_stage: StageCallback | None = None,
) -> IngestionResult:
    """Audio files to a searchable, persisted book.

    Deliberately a plain function rather than a LangGraph. A graph earns its ceremony through
    conditional routing and loops; this path is linear with one gate that only records warnings.
    It becomes a graph when the quality gate gains remediation branches.
    """
    report = on_stage or (lambda stage, detail: None)
    paths = [Path(p) for p in audio_paths]
    if not paths:
        raise IngestionError("no audio files supplied")

    chapters = detect_chapters(paths)
    warnings: list[str] = []

    # Reported per file, not once for the batch. Transcription dominates the runtime — 143 minutes
    # of audio takes ~26 minutes — so a single "transcribing" update leaves the caller unable to
    # distinguish progress from a hang for the entire job.
    parts: list[BookPart] = []
    total_audio = 0.0
    started = perf_counter()
    for position, (path, chapter_id) in enumerate(zip(paths, chapters), start=1):
        report("transcribing", f"file {position} of {len(paths)}: {path.name}")
        logger.info("transcribing %d/%d: %s", position, len(paths), path.name)

        transcript = transcriber.transcribe(path)
        quality = assess(transcript)
        warnings.extend(_describe(path, quality))
        parts.append(BookPart(path, transcript, chapter_id))

        total_audio += transcript.duration
        elapsed = perf_counter() - started
        rate = total_audio / elapsed if elapsed else 0.0
        remaining = _estimate_remaining(position, len(paths), elapsed)
        logger.info(
            "  done %d/%d — %.1f min audio at %.1fx realtime%s",
            position,
            len(paths),
            transcript.duration / 60,
            rate,
            f", ~{remaining/60:.0f} min left" if remaining else "",
        )
        report(
            "transcribing",
            f"file {position} of {len(paths)} done"
            + (f", ~{remaining/60:.0f} min left" if remaining else ""),
        )

    report("validating", f"{len(warnings)} warning(s)")
    segments = assemble_book(parts)
    if not segments:
        # Every file produced nothing, so there is no transcript to index. Failing loudly beats
        # storing an empty book that answers every question with "not mentioned".
        raise IngestionError("transcription produced no speech in any file")

    report("chunking", f"{len(segments)} segments")
    chunks = _chunk(segments, embedder)
    if not chunks:
        raise IngestionError("chunking produced no chunks")

    report("embedding", f"{len(chunks)} chunks")
    vectors = embedder.encode_chunks(chunks)

    report("indexing", f"{len(chunks)} vectors")
    index = build_index(chunks, vectors, embedder.model_name)
    save_index(index, index_dir / book_id)

    transcription_model = parts[0].transcript.model
    metadata.upsert_book(
        book_id=book_id,
        title=title,
        chunks=chunks,
        author=author,
        user_email=user_email,
        embedding_model=embedder.model_name,
        transcription_model=transcription_model,
    )

    return IngestionResult(
        book_id=book_id,
        chunk_count=len(chunks),
        chapter_count=len({c.chapter_id for c in chunks}),
        duration_seconds=max(c.end_time for c in chunks),
        transcription_model=transcription_model,
        warnings=warnings,
    )


def rebuild_index(book_id: str, embedder: Embedder, metadata: MetadataStore, index_dir: Path) -> BookIndex:
    """Rebuilds a FAISS index from stored chunks.

    Possible because SQLite holds chunk text, so recovering a lost or corrupt index costs one
    round of embedding rather than re-transcribing hours of audio.
    """
    chunks = metadata.get_chunks(book_id)
    if not chunks:
        raise IngestionError(f"no chunks stored for book {book_id!r}")
    index = build_index(chunks, embedder.encode_chunks(chunks), embedder.model_name)
    save_index(index, index_dir / book_id)
    return index


def _chunk(segments: Sequence[Segment], embedder: Embedder) -> list[Chunk]:
    return Chunker(embedder.tokenizer).chunk(segments)


def _estimate_remaining(done: int, total: int, elapsed: float) -> float:
    """Extrapolates from files already finished.

    Assumes the remaining files are about as long as those completed, which is a fair assumption
    for chapter files from one recording and a poor one for a mixed batch. Better a rough estimate
    than none — the alternative is a progress bar that conveys only "still running".
    """
    if done >= total or done == 0:
        return 0.0
    return (elapsed / done) * (total - done)


def _describe(path: Path, quality: QualityReport) -> list[str]:
    """Quality problems are recorded, not fatal.

    A transcript can be imperfect and still useful, and the alternative — rejecting the upload —
    discards work the user waited on. The warnings are surfaced on the job so the cause is
    visible rather than silent.
    """
    return [f"{path.name}: {problem}" for problem in quality.problems]
