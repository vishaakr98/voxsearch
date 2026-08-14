from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One transcript segment as emitted by ASR. Times are seconds from media start."""

    text: str
    start: float
    end: float
    chapter_id: int = 1


@dataclass(frozen=True)
class Chunk:
    """One unit of retrieval. chunk_index is assigned after the whole input is chunked."""

    text: str
    chapter_id: int
    start_time: float
    end_time: float
    token_count: int
    chunk_index: int = -1
