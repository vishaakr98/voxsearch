from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence

from app.config import get_settings
from app.nodes.chunking.chapter_detect import BookPart, assemble_book, detect_chapters
from app.nodes.chunking.chunk import Chunk, Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.nodes.transcription.validate import QualityReport, assess
from app.services import tracing
from app.services.faiss_service import BookIndex, build_index, save_index
from app.services import transcript_cache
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
    transcript_dir: Path | None = None,
) -> IngestionResult:
    """Audio files to a searchable, persisted book.

    Deliberately a plain function rather than a LangGraph. A graph earns its ceremony through
    conditional routing and loops; this path is linear with one gate that only records warnings.
    It becomes a graph when the quality gate gains remediation branches.
    """
    report = on_stage or (lambda stage, detail: None)
    # Passed in beside index_dir rather than read from the global settings, so a caller holding
    # test-scoped settings writes its transcripts where it writes everything else. Reading the
    # process-wide default here would have the suite caching into the repo's own data/.
    transcript_dir = transcript_dir or get_settings().transcript_cache_dir
    paths = [Path(p) for p in audio_paths]
    if not paths:
        raise IngestionError("no audio files supplied")

    chapters = detect_chapters(paths)
    warnings: list[str] = []

    # Traced as one run per book with a span per stage. No model calls here, but the stage that
    # dominates the wall clock is transcription and its throughput varies with how hard the
    # machine has been working — which a trace shows per ingestion, where the benchmark harness
    # only shows it on demand.
    with tracing.span(
        f"ingest:{book_id}",
        files=len(paths),
        batch_size=getattr(transcriber, "batch_size", 0),
        transcription_model=getattr(transcriber, "transcript_model", ""),
    ):
        with tracing.span("transcribe", files=len(paths)):
            parts, transcription_warnings = _transcribe_all(
                paths,
                chapters,
                transcriber,
                report,
                book_id=book_id,
                cache_dir=transcript_dir,
            )
        warnings.extend(transcription_warnings)

        report("validating", f"{len(warnings)} warning(s)")
        segments = assemble_book(parts)
        if not segments:
            # Every file produced nothing, so there is no transcript to index. Failing loudly beats
            # storing an empty book that answers every question with "not mentioned".
            raise IngestionError("transcription produced no speech in any file")

        report("chunking", f"{len(segments)} segments")
        with tracing.span("chunk", segments=len(segments)):
            chunks = _chunk(segments, embedder)
        if not chunks:
            raise IngestionError("chunking produced no chunks")

        report("embedding", f"{len(chunks)} chunks")
        with tracing.span("embed", chunks=len(chunks), model=embedder.model_name):
            vectors = embedder.encode_chunks(chunks)

        report("indexing", f"{len(chunks)} vectors")
        with tracing.span("index", vectors=len(chunks)):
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


def _transcribe_all(
    paths: list[Path],
    chapters: Sequence[int],
    transcriber: WhisperTranscriber,
    report: StageCallback,
    book_id: str = "",
    cache_dir: Path | None = None,
) -> tuple[list[BookPart], list[str]]:
    """Transcribes the files concurrently, returning parts in book order.

    One file cannot keep this machine busy. Measured on an M3 (4 performance + 4 efficiency
    cores) over four chapters of real narration: four files at two CTranslate2 threads each ran
    1.44x faster than one file using every core. The split matters more than the fact of
    parallelism — two files at four threads each was *slower* than sequential.

    Unlike batched decoding this costs nothing in quality. Each file is decoded independently with
    identical settings, so the transcript is the same and only the order of completion changes.
    Results are put back into book order before anything downstream sees them, because chapter ids
    drive the spoiler filter and a reordered book leaks content.

    Progress is reported per file rather than once for the batch: transcription dominates the
    runtime, so a single "transcribing" update leaves the caller unable to tell work from a hang.
    Under concurrency it counts completions rather than naming a position, since files no longer
    finish in the order they started.

    Each transcript is cached to disk as it completes, keyed on the file's identity and the
    decoding mode. Since one failed file still fails the whole job, and retrying means re-running
    the ingestion, the cache is what turns that retry from two hours back into seconds — the
    files that already succeeded are not decoded again. `cache_dir=None` disables it, which is
    what the unit tests that construct parts by hand want.
    """
    workers = max(1, min(get_settings().whisper_parallel_files, len(paths)))
    results: dict[int, tuple[BookPart, list[str]]] = {}
    total_audio = 0.0
    started = perf_counter()
    model = getattr(transcriber, "transcript_model", "")
    cached = 0

    def transcribe_one(index: int) -> tuple[BookPart, list[str], bool]:
        path, chapter_id = paths[index], chapters[index]
        transcript = None
        if cache_dir is not None and model:
            transcript = transcript_cache.load(cache_dir, book_id, path, model)

        hit = transcript is not None
        if not hit:
            transcript = transcriber.transcribe(path)
            if cache_dir is not None and model:
                transcript_cache.store(cache_dir, book_id, path, model, transcript)

        # The quality report is recomputed rather than cached: it is microseconds of arithmetic
        # over segments we already have, and caching a *judgement* alongside the data it judges
        # is how the two drift apart when the thresholds move.
        return BookPart(path, transcript, chapter_id), _describe(path, assess(transcript)), hit

    report("transcribing", f"0 of {len(paths)} files done")
    logger.info("transcribing %d file(s), %d at a time", len(paths), workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(transcribe_one, index): index for index in range(len(paths))}
        # Consumed in the submitting thread, so the counters and the reporting need no lock.
        for done, future in enumerate(as_completed(pending), start=1):
            index = pending[future]
            part, problems, hit = future.result()
            results[index] = (part, problems)
            cached += hit

            total_audio += part.transcript.duration
            elapsed = perf_counter() - started
            rate = total_audio / elapsed if elapsed else 0.0
            remaining = _estimate_remaining(done, len(paths), elapsed)
            logger.info(
                "  done %d/%d (%s) — %.1f min audio%s%s",
                done,
                len(paths),
                paths[index].name,
                part.transcript.duration / 60,
                " from cache" if hit else f" at {rate:.1f}x realtime",
                f", ~{remaining/60:.0f} min left" if remaining and not hit else "",
            )
            report(
                "transcribing",
                f"{done} of {len(paths)} files done"
                + (f", ~{remaining/60:.0f} min left" if remaining else ""),
            )

    if cached:
        logger.info("  %d of %d file(s) came from the transcript cache", cached, len(paths))

    ordered = [results[index] for index in range(len(paths))]
    return [part for part, _ in ordered], [note for _, notes in ordered for note in notes]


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
