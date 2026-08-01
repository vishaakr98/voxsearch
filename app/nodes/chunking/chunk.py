from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Iterable, Sequence

from app.config import get_settings

# Terminal punctuation, any closing quotes/brackets trailing it, then the whitespace before
# the next sentence. match.end() is therefore the offset of that sentence's first character.
SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'”’)\]]*\s+")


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


@dataclass(frozen=True)
class _Unit:
    """An indivisible piece of a chapter: the half-open character range [start, end) of one
    sentence, or of one slice of a sentence too long to fit a chunk. Packing never splits
    a unit, so unit boundaries are the only places a chunk can begin or end."""

    start: int
    end: int
    tokens: int


class Chunker:
    """Splits Whisper-style segments into token-bounded chunks.

    Chapter boundaries are hard splits: a chunk spanning two chapters would carry a
    single chapter_id and leak the other chapter past the spoiler filter.
    """

    def __init__(
        self,
        tokenizer,
        size_tokens: int | None = None,
        overlap_tokens: int | None = None,
        silence_gap_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self._tokenizer = tokenizer
        self.size = size_tokens if size_tokens is not None else settings.chunk_size_tokens
        self.overlap = (
            overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens
        )
        self.silence_gap = (
            silence_gap_seconds
            if silence_gap_seconds is not None
            else settings.silence_gap_seconds
        )
        if self.overlap >= self.size:
            raise ValueError(f"overlap ({self.overlap}) must be smaller than size ({self.size})")

    def chunk(self, segments: Iterable[Segment]) -> list[Chunk]:
        """Chunks segments in reading order, numbering the result across all chapters."""
        ordered = sorted(segments, key=lambda s: (s.chapter_id, s.start))
        chunks: list[Chunk] = []
        for chapter_id, group in groupby(ordered, key=lambda s: s.chapter_id):
            chunks.extend(self._chunk_chapter(chapter_id, list(group)))
        return [replace(c, chunk_index=i) for i, c in enumerate(chunks)]

    def _chunk_chapter(self, chapter_id: int, segments: list[Segment]) -> list[Chunk]:
        # Chunking works on one flat string per chapter: offsets stay comparable across
        # segment boundaries, and spans map any offset range back to its source segments.
        text, spans = _concatenate(segments)
        if not text:
            return []

        token_starts = self._token_starts(text)
        seg_starts = [span[0] for span in spans]
        chunks = []
        for group in self._unit_groups(text, spans, token_starts):
            for begin, end, tokens in _pack(group, self.size, self.overlap):
                lo, hi = group[begin].start, group[end - 1].end
                body = text[lo:hi].strip()
                if not body:
                    continue
                # Timestamps come from the segments the range touches, not from the range
                # itself — a chunk is only as precise as the ASR segments underneath it.
                covered = _covering(spans, seg_starts, lo, hi)
                chunks.append(
                    Chunk(
                        text=body,
                        chapter_id=chapter_id,
                        start_time=covered[0].start,
                        end_time=covered[-1].end,
                        token_count=tokens,
                    )
                )
        return chunks

    def _token_starts(self, text: str) -> list[int]:
        """Ascending character offset of every token in text.

        Holding offsets rather than token ids lets any character range be priced by binary
        search, so the text is tokenised once per chapter instead of once per candidate
        chunk. Zero-width entries are dropped: they are artefacts, not real tokens.
        """
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [start for start, end in encoded["offset_mapping"] if end > start]

    def _count(self, token_starts: list[int], start: int, end: int) -> int:
        """Tokens beginning inside [start, end)."""
        return bisect_left(token_starts, end) - bisect_left(token_starts, start)

    def _unit_groups(
        self, text: str, spans: list[tuple[int, int, Segment]], token_starts: list[int]
    ) -> list[list[_Unit]]:
        """Groups are packed independently, so a silence gap can never be crossed.

        Sentence ends are only candidate split points; gaps beyond the threshold mark a
        scene break, where a chunk spanning both sides would blur two subjects together.
        """
        hard = _silence_boundaries(spans, self.silence_gap)
        boundaries = {0, len(text)} | hard
        boundaries.update(match.end() for match in SENTENCE_BREAK.finditer(text))

        groups: list[list[_Unit]] = []
        current: list[_Unit] = []
        # Consecutive marks delimit the units; a hard mark also closes the open group.
        marks = sorted(boundaries)
        for start, end in zip(marks, marks[1:]):
            if start >= end or not text[start:end].strip():
                continue
            if start in hard and current:
                groups.append(current)
                current = []
            current.extend(self._split_oversized(start, end, token_starts))
        if current:
            groups.append(current)
        return groups

    def _split_oversized(self, start: int, end: int, token_starts: list[int]) -> list[_Unit]:
        """Cuts a span longer than one chunk into size-token pieces at token boundaries.

        Without this a single run-on sentence would become a unit no chunk could hold, and
        packing — which never splits a unit — would emit an oversized chunk.
        """
        total = self._count(token_starts, start, end)
        if total <= self.size:
            return [_Unit(start, end, total)]

        # Token index range covering the span: first is its first token, last one past its
        # last. Piece edges snap to token_starts, except the outermost two, which keep the
        # original span edges so no characters are lost to the gap between tokens.
        first = bisect_left(token_starts, start)
        last = bisect_left(token_starts, end)
        pieces = []
        for cut in range(first, last, self.size):
            piece_start = token_starts[cut] if cut > first else start
            stop = cut + self.size
            piece_end = token_starts[stop] if stop < last else end
            pieces.append(_Unit(piece_start, piece_end, min(self.size, last - cut)))
        return pieces


def _concatenate(segments: Sequence[Segment]) -> tuple[str, list[tuple[int, int, Segment]]]:
    """Joins segment texts with single spaces, returning the text and, per segment, the
    half-open [start, end) range it occupies in it. Empty segments are dropped, so spans
    is the authority on what ended up in the text — not the input list.

    The separating space belongs to no segment, which is why spans can have holes and
    lookups must tolerate an offset that lands in one.
    """
    parts: list[str] = []
    spans: list[tuple[int, int, Segment]] = []
    cursor = 0
    for segment in segments:
        body = segment.text.strip()
        if not body:
            continue
        if parts:
            parts.append(" ")
            cursor += 1
        parts.append(body)
        spans.append((cursor, cursor + len(body), segment))
        cursor += len(body)
    return "".join(parts), spans


def _silence_boundaries(spans: list[tuple[int, int, Segment]], threshold: float) -> set[int]:
    """Offsets that open a segment preceded by at least threshold seconds of silence.

    The gap is measured between segments, not inside them, so long pauses mid-segment are
    invisible here — a limit inherited from the granularity of the ASR output.
    """
    marks = set()
    for (_, _, previous), (start, _, current) in zip(spans, spans[1:]):
        if current.start - previous.end >= threshold:
            marks.add(start)
    return marks


def _covering(
    spans: list[tuple[int, int, Segment]], seg_starts: list[int], lo: int, hi: int
) -> list[Segment]:
    """Segments overlapping [lo, hi), in order.

    Scanning starts at the last segment beginning at or before lo, since no earlier one can
    reach past it. Nothing overlaps when lo and hi bracket only an inter-segment space, so
    the fallback attributes the range to the segment on its left rather than returning
    empty and leaving the chunk without timestamps.
    """
    first = max(0, bisect_right(seg_starts, lo) - 1)
    covered = [
        segment for start, end, segment in spans[first:] if start < hi and end > lo
    ]
    return covered or [spans[first][2]]


def _pack(units: Sequence[_Unit], size: int, overlap: int) -> list[tuple[int, int, int]]:
    """Greedily fills windows of at most size tokens, as (begin, end, tokens) unit indices.

    The end > index guard admits the first unit unconditionally, so a unit larger than size
    yields an oversized chunk instead of an empty one. _split_oversized should have
    prevented that upstream; this only keeps the loop from stalling if it did not.
    """
    packed: list[tuple[int, int, int]] = []
    index = 0
    count = len(units)
    while index < count:
        total = 0
        end = index
        while end < count:
            tokens = units[end].tokens
            if end > index and total + tokens > size:
                break
            total += tokens
            end += 1
        packed.append((index, end, total))
        if end >= count:
            break
        index = _step_back(units, index, end, size, overlap)
    return packed


def _step_back(units: Sequence[_Unit], index: int, end: int, size: int, overlap: int) -> int:
    """Overlap is quantised to whole units, so a token budget below one sentence would
    otherwise yield no overlap at all. Carry one unit regardless, capped at half the
    chunk so a long sentence cannot duplicate most of the index.

    Returns the unit index the next window starts at.
    """
    if overlap <= 0:
        return end
    # Walk back from the window's end while the carried units still fit the overlap budget,
    # never past index — a window that restarted where it began would not advance.
    mark = end
    carried = 0
    while mark - 1 > index and carried + units[mark - 1].tokens <= overlap:
        mark -= 1
        carried += units[mark].tokens
    if mark == end and units[end - 1].tokens <= size // 2 and end - 1 > index:
        mark = end - 1
    return mark if mark > index else end
