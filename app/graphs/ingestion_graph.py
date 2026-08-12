"""Ingestion as a graph, for resumability and per-stage testability — not for routing.

**Be honest about why this is a graph**, because the routing is thin: one conditional edge and no
loops. `ingestion.py`'s own docstring argues that "a graph earns its ceremony through conditional
routing and loops", and on those terms it was right. Two things it did not weigh:

1. **One failed file failed the whole job.** `_transcribe_all` called `future.result()`, which
   re-raises, so a twelve-file audiobook that failed on file eleven threw away eleven correct
   transcripts — about two hours at the measured 5.6x realtime. A `Send` fan-out with per-file
   `try/except` isolates that. Note the isolation *must* be in-node: `add_node(error_handler=...)`
   does not fire for a `Send`-created task, so an exception there still kills the run.
2. **`ingestion.py` had no dedicated test file.** Its only coverage was three tests smuggled into
   `test_transcription.py`, while the query graph has 27 — because its nodes are independently
   callable closures and ingestion's stages were locals inside one 90-line function. This gives
   the least-tested module in the app the same property.

**A partial ingestion is not a lesser success, it is a spoiler bug.** `assemble_book` offsets each
part by the cumulative duration of the parts *it was given*, so dropping chapter 11 shifts chapter
12's recording-absolute times about an hour earlier. `assert_retrieval_order` still passes — both keys
still increase — so nothing raises, and a listener genuinely at 10:00:00 gets a cutoff computed
against a compressed timeline, which *over-includes* and surfaces content they have not heard.
There is no duration probe anywhere in this repo to repair the offset; duration comes only from a
completed decode. So any failure halts and indexes nothing. **The user-visible feature is a resume
button, not a partial ingestion.**

(If partial success is ever wanted, the only safe case is a *trailing* run of failures, since
dropping a suffix shifts nothing. Gate it on `failed_chapter_ids == the last k chapter ids`.
Written down deliberately; not built.)

**What resumability means here, and what it does not yet.** Re-running a failed ingestion now
re-decodes only the files that failed, because Phase 8 step 1 put transcripts on disk keyed by
file identity and decoding mode. That is the whole user-visible win and it needs no checkpointer.
What is *not* here: `interrupt()` for chapter-boundary confirmation, and `invoke(None, config)`
resume from a checkpoint. Both need a durable saver, which is Phase 6 — the plan lists them under
this phase without noting that dependency. The graph shape below is the part that has to exist
first either way.
"""

from __future__ import annotations

import logging
import operator
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Callable, NotRequired, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import get_settings
from app.nodes.chunking.chapter_detect import ContentPart, assemble_content, detect_chapters
from app.nodes.chunking.chunk import Chunker
from app.nodes.embedding.embed import Embedder
from app.nodes.transcription.transcribe import WhisperTranscriber
from app.nodes.transcription.validate import assess
from app.services import transcript_cache
from app.services.faiss_service import build_index, save_index
from app.services.metadata_service import MetadataStore

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, str], None]

PROCEED = "proceed"
HALT = "halt"

# The decoding mode is part of the cache key, and the cache is how a transcript travels from the
# fan-out to the fan-in. A transcriber that declares no mode would therefore disable the cache and
# strand every branch's work — so it gets a stable placeholder instead. Real transcribers always
# declare one; this is what stops a missing attribute from becoming a failed ingestion.
UNDECLARED_MODEL = "undeclared"


def decoding_mode(transcriber: WhisperTranscriber) -> str:
    return getattr(transcriber, "transcript_model", "") or UNDECLARED_MODEL


class FileTask(TypedDict):
    """One unit of the fan-out. Carries its own context because a `Send` payload *is* the input."""

    content_id: str
    path: str
    chapter_id: int
    transcript_dir: str
    total_files: int


class IngestionState(TypedDict):
    """Paths and counts only — never transcripts, never vectors.

    The checkpoint serialiser handles numpy natively but turns tuples into lists and warns on
    frozen dataclasses, and a checkpoint carrying every segment of a twelve-hour audiobook is not
    a checkpoint. Carrying paths keeps state small and makes the transcript cache and the
    checkpointer the same substrate: a file recorded as transcribed is a file the fan-in can load.
    """

    content_id: str
    title: str
    author: str
    user_email: str
    audio_paths: list[str]
    index_dir: str
    transcript_dir: str
    transcript_model: str

    chapters: NotRequired[list[int]]
    # Reducers, because the fan-out writes them from N concurrent branches.
    transcribed: Annotated[list[dict[str, Any]], operator.add]
    failed_files: Annotated[list[dict[str, Any]], operator.add]
    warnings: Annotated[list[str], operator.add]

    parts: NotRequired[list[ContentPart]]
    chunk_count: NotRequired[int]
    chapter_count: NotRequired[int]
    duration_seconds: NotRequired[float]
    halted: NotRequired[bool]


def make_plan_ingestion(report: StageCallback, started: list[float]):
    def plan_ingestion(state: IngestionState) -> dict:
        """Resolves chapter ids before anything expensive runs.

        Deliberately ahead of transcription: `detect_chapters` is a regex pass over filenames, so
        re-running it on a resume costs nothing — which is also what would make it the right place
        for Phase 6's chapter-boundary `interrupt()`, since `interrupt()` re-executes its node from
        the start. Putting that inside `transcribe_file` would re-transcribe on every resume.
        """
        paths = [Path(p) for p in state["audio_paths"]]
        chapters = detect_chapters(paths)
        started[0] = perf_counter()
        report("transcribing", f"0 of {len(paths)} files done")
        return {"chapters": chapters}

    return plan_ingestion


def fan_out(state: IngestionState) -> list[Send]:
    """One `Send` per audio file."""
    return [
        Send(
            "transcribe_file",
            FileTask(
                content_id=state["content_id"],
                path=path,
                chapter_id=chapter_id,
                transcript_dir=state["transcript_dir"],
                total_files=len(state["audio_paths"]),
            ),
        )
        for path, chapter_id in zip(state["audio_paths"], state["chapters"])
    ]


def estimate_remaining(done: int, total: int, elapsed: float) -> float:
    """Extrapolates from files already finished.

    Assumes the remaining files are about as long as those completed — fair for chapter files from
    one recording, poor for a mixed batch. Better a rough estimate than none: the alternative is a
    progress line that conveys only "still running", on a job that can run for two hours.
    """
    if done >= total or done == 0:
        return 0.0
    return (elapsed / done) * (total - done)


def make_transcribe_file(
    transcriber: WhisperTranscriber, report: StageCallback, progress: list[int], started: list[float]
):
    def transcribe_file(task: FileTask) -> dict:
        """Decodes one file, or records why it could not be decoded.

        The `try/except` is in the node body rather than an `error_handler=` on the node, because
        LangGraph's error handler does not fire for a task created by `Send` — the exception
        propagates and kills the run, which is the failure this whole phase exists to remove.

        Nothing is raised here. A failure becomes a row in `failed_files`, the fan-in sees it, and
        the run halts before anything is indexed.
        """
        path = Path(task["path"])
        model = decoding_mode(transcriber)
        cache_dir = Path(task["transcript_dir"])

        try:
            transcript = transcript_cache.load(cache_dir, task["content_id"], path, model)

            from_cache = transcript is not None
            if not from_cache:
                transcript = transcriber.transcribe(path)
                transcript_cache.store(cache_dir, task["content_id"], path, model, transcript)
        except Exception as error:  # noqa: BLE001 - one bad file must not fail eleven good ones
            logger.warning("transcription failed for %s: %s", path.name, error)
            return {"failed_files": [{"path": str(path), "error": f"{type(error).__name__}: {error}"}]}

        # The quality report is recomputed rather than cached: microseconds of arithmetic over
        # segments already in hand, and caching a *judgement* beside the data it judges is how the
        # two drift apart when the thresholds move.
        problems = [f"{path.name}: {problem}" for problem in assess(transcript).problems]

        # Completions rather than positions: branches finish out of order, so "file 2 of 3" would
        # name whichever happened to land. `list.append` is atomic under the GIL, and the read of
        # `len` afterwards can only understate a concurrent completion — a progress line that is
        # briefly one behind is not worth a lock on the transcription path.
        progress.append(1)
        done = len(progress)
        remaining = estimate_remaining(done, task["total_files"], perf_counter() - started[0])
        report(
            "transcribing",
            f"{done} of {task['total_files']} files done"
            + (f", ~{remaining / 60:.0f} min left" if remaining else ""),
        )
        logger.info(
            "  done (%s) — %.1f min audio%s",
            path.name,
            transcript.duration / 60,
            " from cache" if from_cache else "",
        )
        return {
            "transcribed": [{"path": str(path), "chapter_id": task["chapter_id"]}],
            "warnings": problems,
        }

    return transcribe_file


def make_collect_transcripts(transcriber: WhisperTranscriber, report: StageCallback):
    def collect_transcripts(state: IngestionState) -> dict:
        """Fan-in. Asserts completeness, not merely order.

        A correction to the comment this replaces: `_transcribe_all` claimed reordering mattered
        because "chapter ids drive the spoiler filter", but `assemble_book` sorts internally, so
        the timeline was safe whatever order files arrived in. What actually depended on ordering
        was `parts[0].transcript.model` and the order of warnings. So: sort for determinism and
        reporting, and assert **completeness** for correctness — that is the property a fan-out can
        genuinely lose.

        Transcripts are reloaded from the cache rather than carried through state (see
        `IngestionState`). A file recorded as transcribed is by construction a file the cache can
        return, because the branch that recorded it wrote it.
        """
        if state.get("failed_files"):
            return {}

        planned = len(state["audio_paths"])
        if len(state["transcribed"]) != planned:
            missing = planned - len(state["transcribed"])
            return {
                "failed_files": [
                    {"path": "", "error": f"{missing} file(s) produced no transcript and no error"}
                ]
            }

        model = decoding_mode(transcriber)
        cache_dir = Path(state["transcript_dir"])
        parts: list[ContentPart] = []
        for record in sorted(state["transcribed"], key=lambda item: item["chapter_id"]):
            path = Path(record["path"])
            transcript = transcript_cache.load(cache_dir, state["content_id"], path, model)
            if transcript is None:
                return {
                    "failed_files": [
                        {"path": str(path), "error": "transcript was not recoverable from the cache"}
                    ]
                }
            parts.append(ContentPart(path, transcript, record["chapter_id"]))

        chapter_ids = {part.chapter_id for part in parts}
        if chapter_ids != set(state["chapters"]):
            return {
                "failed_files": [
                    {"path": "", "error": f"chapter set {sorted(chapter_ids)} does not match the plan"}
                ]
            }

        report("validating", f"{len(state.get('warnings') or [])} warning(s)")
        return {"parts": parts}

    return collect_transcripts


def route_on_transcripts(state: IngestionState) -> str:
    """Any failure halts. See the module docstring for why partial is worse than none."""
    return HALT if state.get("failed_files") else PROCEED


def halt_for_resume(state: IngestionState) -> dict:
    """Terminal. Indexes nothing and says which files to retry.

    Re-running the ingestion is the resume: every file that already succeeded is in the transcript
    cache and will not be decoded again.
    """
    names = ", ".join(Path(f["path"]).name or "?" for f in state["failed_files"])
    logger.warning("ingestion halted; nothing indexed. Re-run to retry: %s", names)
    return {
        "halted": True,
        "warnings": [
            f"ingestion halted without indexing: {len(state['failed_files'])} file(s) failed "
            f"({names}). Re-running will re-transcribe only those files."
        ],
    }


def make_build_index(embedder: Embedder, metadata: MetadataStore, report: StageCallback):
    def build_and_store(state: IngestionState) -> dict:
        """Assemble, chunk, embed, index and record — the linear tail, unchanged in substance.

        Kept as one node rather than five. The plan draws five, but they share no branch and every
        one of them would have to carry chunks or vectors through state to reach the next, which
        `IngestionState` exists to prevent. Splitting them buys diagram symmetry and costs the
        state discipline; the stage *reporting* is what the frontend reads and that is preserved.
        """
        parts = state["parts"]
        segments = assemble_content(parts)
        if not segments:
            return {
                "failed_files": [{"path": "", "error": "transcription produced no speech in any file"}]
            }

        report("chunking", f"{len(segments)} segments")
        chunks = Chunker(embedder.tokenizer).chunk(segments)
        if not chunks:
            return {"failed_files": [{"path": "", "error": "chunking produced no chunks"}]}

        report("embedding", f"{len(chunks)} chunks")
        vectors = embedder.encode_chunks(chunks)

        report("indexing", f"{len(chunks)} vectors")
        index = build_index(chunks, vectors, embedder.model_name)
        save_index(index, Path(state["index_dir"]) / state["content_id"])

        metadata.upsert_content(
            content_id=state["content_id"],
            title=state["title"],
            chunks=chunks,
            author=state["author"],
            user_email=state["user_email"],
            embedding_model=embedder.model_name,
            transcription_model=parts[0].transcript.model,
        )
        return {
            "chunk_count": len(chunks),
            "chapter_count": len({c.chapter_id for c in chunks}),
            "duration_seconds": max(c.end_time for c in chunks),
            "transcript_model": parts[0].transcript.model,
        }

    return build_and_store


def build_ingestion_graph(
    embedder: Embedder,
    transcriber: WhisperTranscriber,
    metadata: MetadataStore,
    on_stage: StageCallback | None = None,
):
    """Compiles the ingestion pipeline, following `build_query_graph`'s closure-injection pattern.

    Dependencies are captured in closures rather than carried in state, for the same reason as the
    query graph: state stays serialisable and each node remains callable on its own in a test.
    """
    report = on_stage or (lambda stage, detail: None)
    progress: list[int] = []
    started: list[float] = [perf_counter()]

    graph = StateGraph(IngestionState)
    graph.add_node("plan_ingestion", make_plan_ingestion(report, started))
    graph.add_node("transcribe_file", make_transcribe_file(transcriber, report, progress, started))
    # defer=True holds the fan-in until every branch has landed, including the failed ones —
    # without it a single fast failure could route to halt while decodes were still running.
    graph.add_node("collect_transcripts", make_collect_transcripts(transcriber, report), defer=True)
    graph.add_node("halt_for_resume", halt_for_resume)
    graph.add_node("build_and_store", make_build_index(embedder, metadata, report))

    graph.add_edge(START, "plan_ingestion")
    graph.add_conditional_edges("plan_ingestion", fan_out, ["transcribe_file"])
    graph.add_edge("transcribe_file", "collect_transcripts")
    graph.add_conditional_edges(
        "collect_transcripts",
        route_on_transcripts,
        {PROCEED: "build_and_store", HALT: "halt_for_resume"},
    )
    graph.add_conditional_edges(
        "build_and_store",
        route_on_transcripts,
        {PROCEED: END, HALT: "halt_for_resume"},
    )
    graph.add_edge("halt_for_resume", END)
    return graph.compile()


def ingestion_config() -> dict:
    """The concurrency cap, which is a measured value and not a default.

    Without it a twelve-file recording launches twelve concurrent decodes on the executor's default
    `min(32, cpu+4)` pool. Measured on an M3: four files at two CTranslate2 threads each ran 1.44x
    faster than one file using every core, while two files at four threads each was *slower* than
    sequential. Losing this cap is a silent 1.44x regression plus CPU thrash on a machine that is
    also answering questions, so a test asserts it is passed.
    """
    return {"max_concurrency": get_settings().whisper_parallel_files}
