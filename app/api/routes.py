from __future__ import annotations

import json
import logging
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.api.deps import Services, get_services, make_content_id
from app.api.models import (
    AskRequest,
    AudioFile,
    AskResponse,
    ContentDetail,
    ContentSummary,
    ChapterSummary,
    HealthResponse,
    IndexStats,
    JobResponse,
    RetrievedChunk,
    UploadResponse,
)
from app.nodes.chunking.chapter_detect import detect_chapters
from app.graphs.states import new_query_state
from app.nodes.generation.self_check import citations
from app.services.ingestion import IngestionError, ingest_content
from app.services.job_service import JobRecord
from app.services.llm_service import llm_available
from app.services.metadata_service import ContentRecord

logger = logging.getLogger(__name__)
router = APIRouter()

Deps = Annotated[Services, Depends(get_services)]


def in_content_order(paths) -> list[Path]:
    """The single ordering rule for a recording's audio files.

    Ingestion, the audio listing, and reprocessing must agree, or the same file is assigned
    different chapter numbers by different code paths — playback links point at the wrong file and
    reprocessing reshuffles the recording. Sorting by filename is chosen over upload order because
    upload order is not persisted, so honouring it at ingest and losing it everywhere else would be
    worse than ignoring it consistently.

    Numbered filenames therefore decide chapter order; unnumbered files fall back to this sort.
    """
    return sorted(paths, key=lambda path: path.name.lower())


def job_response(job: JobRecord) -> JobResponse:
    return JobResponse(
        job_id=job.job_id,
        content_id=job.content_id,
        title=job.title,
        user_email=job.user_email,
        status=job.status,
        stage=job.stage,
        progress=job.progress,
        detail=job.detail,
        error=job.error,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.get("/health", response_model=HealthResponse)
def health(services: Deps) -> HealthResponse:
    """Reports whether the optional LLM is reachable rather than only that the process is up.

    A caller needs to know it will get excerpts instead of a generated answer, and that is not
    visible from a 200 alone.
    """
    return HealthResponse(
        status="ok",
        embedding_model=services.embedder.model_name,
        llm_model=services.settings.llm_model_in_use,
        llm_available=llm_available(services.llm),
        transcription_model=services.settings.whisper_model,
        content=services.metadata.count_content(),
    )


@router.post("/upload-audio", response_model=UploadResponse, status_code=202)
def upload_audio(
    services: Deps,
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    title: str = Form(...),
    author: str = Form(""),
    user_email: str = Form(""),
    fast: bool = Form(False),
) -> UploadResponse:
    """Accepts audio, then transcribes and indexes it in the background.

    Returns 202 rather than 200: transcription of a whole recording runs for tens of minutes — measured
    at 11.6x realtime sustained, so about an hour for a twelve-hour audiobook. Holding the request
    open would time out and tell the caller nothing about progress.

    `fast` selects batched decoding for this recording, roughly halving that at the cost of coarser
    segments: a citation can then start playback up to ~26s before the line it quotes, against ~4s.
    Per recording because it is a per-recording judgement — a reference work wants the precision, a long
    series probably wants the throughput.
    """
    if not files:
        raise HTTPException(status_code=400, detail="no files supplied")

    content_id = make_content_id(title)
    destination = services.upload_dir_for(content_id)
    destination.mkdir(parents=True, exist_ok=True)

    limit = services.settings.upload_max_mb * 1024 * 1024
    allowed = services.settings.audio_suffixes
    saved: list[Path] = []

    try:
        for upload in files:
            name = Path(upload.filename or "audio").name
            if Path(name).suffix.lower() not in allowed:
                raise HTTPException(
                    status_code=415,
                    detail=f"{name}: unsupported format, expected one of {sorted(allowed)}",
                )
            # Uploads are reduced to a basename, so two files selected from different directories
            # would overwrite each other on disk while both counting towards the chapter list.
            # Ingestion would then see two chapters where the listing sees one, and the second
            # would have no file to play back.
            if any(saved_path.name == name for saved_path in saved):
                raise HTTPException(
                    status_code=400,
                    detail=f"{name}: duplicate filename, every file must have a distinct name",
                )
            target = destination / name
            with target.open("wb") as handle:
                shutil.copyfileobj(upload.file, handle, length=1024 * 1024)
            if target.stat().st_size == 0:
                raise HTTPException(status_code=400, detail=f"{name} is empty")
            if target.stat().st_size > limit:
                raise HTTPException(
                    status_code=413,
                    detail=f"{name} exceeds {services.settings.upload_max_mb} MB",
                )
            saved.append(target)
    except HTTPException:
        # Leaving a partial upload on disk would let a retry pick up files from the failed
        # attempt and silently ingest a mixture of the two.
        shutil.rmtree(destination, ignore_errors=True)
        raise

    ordered = in_content_order(saved)
    job = services.jobs.create(content_id=content_id, title=title, user_email=user_email)
    background.add_task(
        run_ingestion,
        services,
        job.job_id,
        content_id,
        title,
        author,
        user_email,
        ordered,
        services.settings.whisper_fast_batch_size if fast else 0,
    )
    return UploadResponse(
        job_id=job.job_id,
        content_id=content_id,
        files=[path.name for path in ordered],
        message="accepted; poll /jobs/{job_id} for progress",
    )


@router.post("/process-audio/{content_id}", response_model=UploadResponse, status_code=202)
def process_audio(services: Deps, background: BackgroundTasks, content_id: str) -> UploadResponse:
    """Re-runs ingestion over audio already uploaded for a recording.

    Useful after changing chunk size or the embedding model, which requires re-chunking and
    re-embedding but not re-uploading. The specification pairs this with /upload-audio as a
    separate trigger step; making it a re-processing entry point is more useful than requiring
    two calls to ingest once.
    """
    content = services.metadata.get_content(content_id)
    audio = in_content_order(
        path
        for path in services.upload_dir_for(content_id).glob("*")
        if path.suffix.lower() in services.settings.audio_suffixes
    )
    if not audio:
        raise HTTPException(status_code=404, detail=f"no stored audio for content {content_id!r}")

    title = content.title if content else content_id
    author = content.author if content else ""
    user_email = content.user_email if content else ""

    job = services.jobs.create(content_id=content_id, title=title, user_email=user_email)
    background.add_task(
        run_ingestion, services, job.job_id, content_id, title, author, user_email, audio
    )
    return UploadResponse(
        job_id=job.job_id,
        content_id=content_id,
        files=[path.name for path in audio],
        message="reprocessing; poll /jobs/{job_id} for progress",
    )


def run_ingestion(
    services: Services,
    job_id: str,
    content_id: str,
    title: str,
    author: str,
    user_email: str,
    audio: list[Path],
    batch_size: int | None = None,
) -> None:
    """Background worker. Never raises: an unhandled error would leave the job 'running' forever."""
    try:
        result = ingest_content(
            audio_paths=audio,
            content_id=content_id,
            title=title,
            embedder=services.embedder,
            transcriber=services.transcriber_for(batch_size),
            metadata=services.metadata,
            index_dir=services.settings.faiss_store_dir,
            transcript_dir=services.settings.transcript_cache_dir,
            author=author,
            user_email=user_email,
            on_stage=lambda stage, detail: services.jobs.advance(job_id, stage, detail),
        )
        services.invalidate(content_id)
        detail = f"{result.chunk_count} chunks across {result.chapter_count} chapter(s)"
        if result.warnings:
            detail += f"; {len(result.warnings)} quality warning(s): {result.warnings[0]}"
        services.jobs.complete(job_id, detail)
    except IngestionError as error:
        services.jobs.fail(job_id, str(error))
    except Exception as error:  # noqa: BLE001 - a job must always reach a terminal state
        logger.exception("ingestion failed for %s", content_id)
        services.jobs.fail(job_id, f"{type(error).__name__}: {error}")


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(services: Deps, job_id: str) -> JobResponse:
    job = services.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id!r}")
    return job_response(job)


@router.get("/jobs/user/{email}", response_model=list[JobResponse])
def list_jobs(services: Deps, email: str) -> list[JobResponse]:
    return [job_response(job) for job in services.jobs.list_for_user(email)]


# `/books` stays for one release. The frontend in this repo is updated in the same commit, so the
# alias is for clients outside it — and `include_in_schema=False` keeps the deprecated spelling out
# of the OpenAPI document, so nothing new is written against it.
@router.get("/books", response_model=list[ContentSummary], include_in_schema=False, deprecated=True)
@router.get("/content", response_model=list[ContentSummary])
def list_content(services: Deps, user_email: str | None = None) -> list[ContentSummary]:
    return [
        ContentSummary(
            content_id=content.content_id,
            title=content.title,
            author=content.author,
            chapter_count=content.chapter_count,
            chunk_count=content.chunk_count,
            duration_seconds=content.duration_seconds,
            created_at=content.created_at,
        )
        for content in services.metadata.list_content(user_email)
    ]


@router.get(
    "/books/{content_id}", response_model=ContentDetail, include_in_schema=False, deprecated=True
)
@router.get("/content/{content_id}", response_model=ContentDetail)
def get_content(services: Deps, content_id: str) -> ContentDetail:
    content = services.metadata.get_content(content_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"unknown content {content_id!r}")
    return ContentDetail(
        content_id=content.content_id,
        title=content.title,
        author=content.author,
        chapter_count=content.chapter_count,
        chunk_count=content.chunk_count,
        duration_seconds=content.duration_seconds,
        created_at=content.created_at,
        embedding_model=content.embedding_model,
        transcription_model=content.transcription_model,
        chapters=[ChapterSummary(**row) for row in services.metadata.get_chapters(content_id)],
    )


@router.delete("/books/{content_id}", status_code=204, include_in_schema=False, deprecated=True)
@router.delete("/content/{content_id}", status_code=204)
def delete_content(services: Deps, content_id: str) -> None:
    if not services.metadata.delete_content(content_id):
        raise HTTPException(status_code=404, detail=f"unknown content {content_id!r}")
    services.invalidate(content_id)
    shutil.rmtree(services.settings.faiss_store_dir / content_id, ignore_errors=True)


def cited_references(answer: str, references: list[dict]) -> list[dict]:
    """Narrows playback references to the ones the answer actually cites.

    State carries every chunk the model was shown, which is the right thing for grounding checks
    but wrong for a UI: a refusal would arrive with a playback link, and a one-citation answer
    with three. If the answer cites nothing, nothing is offered.
    """
    cited = {(chapter, seconds // 60) for chapter, seconds in citations(answer)}
    if not cited:
        return []
    return [
        reference
        for reference in references
        if (reference["chapter_id"], int(reference["start_time"]) // 60) in cited
    ]


@router.post("/qa/ask", response_model=AskResponse)
def ask(services: Deps, request: AskRequest) -> AskResponse:
    """Runs the query graph.

    A synchronous endpoint on purpose: the pipeline is CPU-bound and makes blocking model calls,
    so declaring it `async def` would block the event loop for the whole request and stall every
    other caller. Starlette runs sync endpoints in a threadpool instead.
    """
    if services.metadata.get_content(request.content_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown content {request.content_id!r}")

    state = new_query_state(
        query=request.query,
        content_id=request.content_id,
        until_chapter=request.until_chapter,
        until_time_seconds=request.until_time_seconds,
        session_id=request.session_id,
        user_email=request.user_email,
    )

    started = time.perf_counter()
    try:
        final = services.graph.invoke(state, config=graph_config(request, streamed=False))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no index for content {request.content_id!r}")
    elapsed = time.perf_counter() - started

    return build_ask_response(final, elapsed)


def graph_config(request: AskRequest, streamed: bool) -> dict:
    """Names the run and tags it with what the question was asked about.

    Without this every trace is called "LangGraph" and carries only the state diff, which makes a
    library of them impossible to tell apart. The query text is deliberately not duplicated here —
    it is already the graph's input, and repeating it would send it twice.
    """
    return {
        "run_name": f"ask:{request.content_id}",
        "metadata": {
            "content_id": request.content_id,
            "until_chapter": request.until_chapter,
            "until_time_seconds": request.until_time_seconds,
            "session_id": request.session_id,
            "user_email": request.user_email,
            "streamed": streamed,
        },
    }


def build_ask_response(final: dict, elapsed: float) -> AskResponse:
    return AskResponse(
        answer=final.get("answer", ""),
        query_type=final.get("query_type", ""),
        query_scope=final.get("query_scope", ""),
        top_k=final.get("top_k", 0),
        audio_references=cited_references(
            final.get("answer", ""), final.get("audio_references", []) or []
        ),
        retrieved=[
            RetrievedChunk(
                chapter_id=chunk["chapter_id"],
                start_time=chunk["start_time"],
                end_time=chunk["end_time"],
                score=chunk["score"],
                text=chunk["text"],
            )
            for chunk in final.get("context_chunks") or final.get("retrieved_chunks") or []
        ],
        chunks_visible=final.get("permitted_cutoff", 0),
        chunks_total=final.get("total_chunks", 0),
        requery_count=final.get("requery_count", 0),
        retry_count=final.get("retry_count", 0),
        self_check=final.get("self_check_results", {}),
        warnings=final.get("errors", []),
        elapsed_seconds=round(elapsed, 2),
    )


@router.post("/qa/ask/stream")
async def ask_stream(services: Deps, request: AskRequest) -> StreamingResponse:
    """The same query, delivered as it happens.

    Answering takes tens of seconds, nearly all of it the two model calls. Waiting for the whole
    pipeline before showing anything means a spinner for the entire time with no way to tell work
    from a hang; the first token arrives in a couple of seconds.

    The graph is unchanged and still runs to completion — verification, retries and all. This only
    forwards what it produces on the way. The final `done` event carries exactly the payload
    `/qa/ask` would have returned, so a caller that cannot stream loses nothing but the wait.

    Async on purpose, and it is the one place in this module that should be. `astream` runs the
    graph's sync nodes in an executor without blocking the loop, which is what lets this endpoint
    forward events while the pipeline is still working — where `/qa/ask` has nothing to forward and
    stays sync so Starlette's threadpool absorbs the blocking call.
    """
    if services.metadata.get_content(request.content_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown content {request.content_id!r}")

    state = new_query_state(
        query=request.query,
        content_id=request.content_id,
        until_chapter=request.until_chapter,
        until_time_seconds=request.until_time_seconds,
        session_id=request.session_id,
        user_email=request.user_email,
    )
    def event(kind: str, payload) -> str:
        return f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

    async def body():
        started = time.perf_counter()
        final: dict = {}
        generation = None
        try:
            async for mode, payload in services.graph.astream(
                state,
                stream_mode=["updates", "messages", "values"],
                config=graph_config(request, streamed=True),
            ):
                if mode == "values":
                    # Fully-reduced state after each superstep. Reading `final` from here rather
                    # than merging `updates` payloads is the reducer fix: a merge assigns, so
                    # `errors` and `requery_history` came out last-writer-wins and this endpoint
                    # disagreed with /qa/ask about what went wrong.
                    final = payload
                elif mode == "updates":
                    for node in payload:
                        yield event("stage", node)
                else:
                    chunk, meta = payload
                    # Every chat-model call in the graph streams, not just this one — without this
                    # filter the self-check's grounding audit would stream its JSON to the browser
                    # as if it were the answer. The ContextVar sink got this for free by only ever
                    # being consulted by the completion path.
                    if meta.get("langgraph_node") != "generate":
                        continue
                    # A rejected answer is regenerated, and the reader must see it replaced rather
                    # than appended to. `langgraph_step` increments on the bump_retry -> generate
                    # loop, so the boundary is exact rather than guessed at.
                    step = meta.get("langgraph_step")
                    if step != generation:
                        generation = step
                        yield event("start", "")
                    # `.text` rather than `.content`: content may be a string or a list of blocks
                    # depending on an env-var-driven output version, and the trailing chunk of a
                    # completion carries none of either.
                    if chunk.text:
                        yield event("token", chunk.text)
            yield event("done", build_ask_response(final, time.perf_counter() - started).model_dump())
        except KeyError:
            yield event("error", f"no index for content {request.content_id!r}")
        except Exception as error:  # noqa: BLE001 - the stream must always terminate
            logger.exception("streaming ask failed for %s", request.content_id)
            yield event("error", f"{type(error).__name__}: {error}")

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        # Without this an nginx or similar in front would buffer the whole response and undo the
        # point of streaming it.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def stats_from_metadata(services: Services, content: ContentRecord, chapters: list[int]) -> IndexStats:
    """Index statistics without touching the index.

    Dimension comes from the live embedder rather than the stored vectors. A recording embedded by a
    different model would report today's width, which is a cosmetic inaccuracy in a stats view and
    the price of not loading the index to find out.
    """
    return IndexStats(
        content_id=content.content_id,
        vectors=content.chunk_count,
        dimension=services.embedder.dimension,
        embedding_model=content.embedding_model or services.embedder.model_name,
        chapters=chapters,
        duration_seconds=content.duration_seconds,
    )


@router.get("/vector-db/stats", response_model=list[IndexStats])
def index_stats(services: Deps) -> list[IndexStats]:
    """Served from SQLite, which already holds every field this returns.

    Reading the indexes here meant one load per recording into a cache nothing evicts, so opening the
    admin page pulled the whole library into memory. Worse, `index_for` rebuilds when an index file
    is missing — so a single GET could re-embed every recording in the library, synchronously, inside
    the request.
    """
    chapters = services.metadata.chapters_by_content()
    return [
        stats_from_metadata(services, content, chapters.get(content.content_id, []))
        for content in services.metadata.list_content()
    ]


@router.get("/vector-db/stats/{content_id}", response_model=IndexStats)
def index_stats_for(services: Deps, content_id: str) -> IndexStats:
    content = services.metadata.get_content(content_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"no index for content {content_id!r}")
    chapters = [row["chapter_id"] for row in services.metadata.get_chapters(content_id)]
    return stats_from_metadata(services, content, chapters)


@router.get(
    "/books/{content_id}/audio",
    response_model=list[AudioFile],
    include_in_schema=False,
    deprecated=True,
)
@router.get("/content/{content_id}/audio", response_model=list[AudioFile])
def list_audio(services: Deps, content_id: str) -> list[AudioFile]:
    """The audio files stored for a recording, with the chapter each maps to.

    Exposed so the frontend can be a pure HTTP client: playback needs the bytes, and sharing a
    volume between processes would tie the two together for no benefit.
    """
    if services.metadata.get_content(content_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown content {content_id!r}")

    paths = in_content_order(
        path
        for path in services.upload_dir_for(content_id).glob("*")
        if path.suffix.lower() in services.settings.audio_suffixes
    )
    chapters = detect_chapters(paths)
    return [
        AudioFile(filename=path.name, chapter_id=chapter, size_bytes=path.stat().st_size)
        for path, chapter in zip(paths, chapters)
    ]


@router.get("/books/{content_id}/audio/{filename}", include_in_schema=False, deprecated=True)
@router.get("/content/{content_id}/audio/{filename}")
def stream_audio(services: Deps, content_id: str, filename: str) -> FileResponse:
    """Serves one stored audio file.

    `filename` is reduced to its basename before use: it arrives from a URL, and joining a
    caller-supplied path to a directory is the classic traversal hole. The suffix allow-list is a
    second gate — this endpoint must only ever serve audio the service itself stored.
    """
    safe = Path(filename).name
    if Path(safe).suffix.lower() not in services.settings.audio_suffixes:
        raise HTTPException(status_code=404, detail="not an audio file")

    path = services.upload_dir_for(content_id) / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no audio {safe!r} for content {content_id!r}")
    # Derived, not hardcoded: a browser told an AIFF or FLAC file is audio/mpeg will refuse to
    # play it, which would break the citation playback this endpoint exists for.
    media_type = mimetypes.guess_type(safe)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type, filename=safe)
