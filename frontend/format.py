"""Pure presentation helpers, deliberately free of Streamlit.

Kept separate from app.py for two reasons: these are the only parts with logic worth asserting
directly, and `frontend/app.py` collides with the backend's `app` package on import, so a module
that must be importable by name cannot live there.
"""

from __future__ import annotations

STAGE_LABELS = {
    # Ingestion job stages.
    "queued": "Queued",
    "transcribing": "Transcribing audio",
    "validating": "Checking transcript quality",
    "chunking": "Splitting into passages",
    "embedding": "Building embeddings",
    "indexing": "Writing the index",
    "done": "Done",
    # Query graph nodes, reported while an answer is being streamed. Named for what the reader is
    # waiting on rather than for the node, which is an implementation detail.
    "analyse_query": "Reading the question",
    "spoiler_filter": "Applying your progress",
    "faiss_search": "Searching the recording",
    "score_relevance": "Ranking passages",
    "requery": "Rephrasing the search",
    "context_assembly": "Gathering passages",
    "generate": "Writing the answer",
    "self_check": "Checking the answer",
    "bump_retry": "Trying again",
    "disclaim": "Adding a caveat",
    "no_content": "Nothing found",
}


def timestamp(seconds: float) -> str:
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes}:{remainder:02d}"


def stage_label(stage: str) -> str:
    return STAGE_LABELS.get(stage, stage)


def playback_offset(citation_start: float, chapter_start: float) -> int:
    """Converts a content-absolute citation into an offset within its chapter's audio file.

    Citations are recording-absolute because the index requires globally increasing time, but each
    uploaded file restarts at zero. Seeking with the raw citation would land further into the
    chapter the later it appears in the recording — by an hour, deep into a long recording.
    """
    return max(int(citation_start - chapter_start), 0)


def precision_note(transcription_model: str) -> str:
    """Explains what a content's transcription mode means for the citations it produces.

    The model name records the mode — `faster-whisper-base-batched8` — but "batched8" says nothing
    to a reader wondering why playback starts before the line they clicked. Only recordings ingested
    that way get a note; the precise default needs no explanation.
    """
    if "batched" not in transcription_model:
        return ""
    return (
        "Processed in fast mode: playback may start up to ~26 seconds before a cited line, "
        "against ~4 seconds for a normally processed content."
    )


def progress_summary(until_chapter: int, until_time: float) -> str:
    if until_chapter:
        return f"up to chapter {until_chapter}"
    if until_time:
        return f"up to {timestamp(until_time)}"
    return "everything"
