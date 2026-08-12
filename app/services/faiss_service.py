from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from app.nodes.chunking.chunk import Chunk

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


LINEAR = "linear"
EPISODIC = "episodic"
NONE = "none"
PROGRESS_MODES = (LINEAR, EPISODIC, NONE)


def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Coalesces adjacent ranges, so a contiguous region is one selector rather than several."""
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and merged[-1][1] == start:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    position: int


class ContentIndex:
    """Exact inner-product index over normalised vectors, ordered so that spoiler filtering is a
    union of contiguous ranges.

    Chunks are stored in (chapter_id, start_time) order, so every chapter occupies a contiguous
    block of positions and anything a listener may see is a union of those blocks — which FAISS can
    restrict with an IDSelectorRange, or an IDSelectorOr of several, *inside the flat scan* at no
    measurable cost. Filtering in the scan rather than after it is what keeps `top_k` filled from
    permitted candidates only.

    `progress_mode` decides how the bounds are read, and it is a property of the built index rather
    than of the query. Under `linear` timestamps are content-absolute and the permitted region is a
    prefix. Under `episodic` each chapter restarts at 0:00, so a time bound means "into this
    episode" — which is why the region stops being expressible as one integer.

    Violating the ordering does not raise at search time, it silently returns forbidden chunks, so
    it is asserted at build time instead.
    """

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[Chunk],
        model_name: str,
        progress_mode: str = LINEAR,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.model_name = model_name
        # A property of the *built* index, never a search argument: the timeline convention is
        # baked into the stored start_time values, so a caller cannot supply it and layer 3 stays
        # pure — no caller passes policy, just as no caller passes a cutoff.
        self.progress_mode = progress_mode
        self._chapters = [c.chapter_id for c in chunks]
        self._starts = [c.start_time for c in chunks]

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dimension(self) -> int:
        return self.index.d

    def permitted_ranges(
        self, until_chapter: int = 0, until_time_seconds: float = 0.0
    ) -> list[tuple[int, int]]:
        """The permitted region as half-open position ranges. **The single derivation.**

        Everything else here — the selector, the count, the predicate — is a view of this list, so
        the rule exists once. That is the whole point of the three-way split: `permitted_cutoff`
        used to be two different things wearing one name, a selector input consumed inside
        `search` and a *count* that three things outside retrieval read as an integer.

        Ranges rather than a single bound because permission stops being a prefix under
        `episodic`. Chunks stay sorted by `(chapter_id, start_time)`, so every chapter occupies a
        contiguous block and any permitted set is a union of blocks — which is what keeps the
        filter exact and in-scan rather than a metadata post-filter.
        """
        if not self.chunks or self.progress_mode == NONE:
            return [(0, len(self.chunks))] if self.chunks else []

        if self.progress_mode == EPISODIC:
            return self._episodic_ranges(until_chapter, until_time_seconds)

        cutoff = len(self.chunks)
        if until_chapter > 0:
            cutoff = min(cutoff, bisect_right(self._chapters, until_chapter))
        if until_time_seconds > 0:
            cutoff = min(cutoff, bisect_right(self._starts, until_time_seconds))
        return [(0, cutoff)] if cutoff > 0 else []

    def _episodic_ranges(
        self, until_chapter: int, until_time_seconds: float
    ) -> list[tuple[int, int]]:
        """Per-chapter timelines: `until_time_seconds` is relative to the current chapter.

        Under `linear` a time bound is content-absolute and applies across the whole recording.
        Under `episodic` every chapter restarts at 0:00, so the same number means "30 seconds into
        episode 5", and applying it globally would be nonsense — it would permit only the opening
        of episode 1.

        Chapters strictly before `until_chapter` are permitted in full: reaching episode 5 means
        having played 1 through 4. The set case a listener could also be in (heard 1, 2 and 5, not
        3 and 4) is not expressible in today's API, which carries a single bound — the range list
        is what makes it a change to this method rather than to every consumer.
        """
        if until_chapter <= 0 and until_time_seconds <= 0:
            return [(0, len(self.chunks))]

        ranges: list[tuple[int, int]] = []
        for chapter in sorted(set(self._chapters)):
            if until_chapter and chapter > until_chapter:
                break
            start = bisect_left(self._chapters, chapter)
            end = bisect_right(self._chapters, chapter)
            if until_chapter and chapter == until_chapter and until_time_seconds > 0:
                end = bisect_right(self._starts, until_time_seconds, start, end)
            if end > start:
                ranges.append((start, end))
        return _merge(ranges)

    def permitted_selector(self, until_chapter: int = 0, until_time_seconds: float = 0.0):
        """The faiss object, or None when everything is permitted.

        **Never enters state.** It is not checkpoint-serialisable and would violate the plain-dicts
        rule the graph depends on. It is constructed and consumed entirely inside `search`.

        `IDSelectorOr` composes several `IDSelectorRange`s and still filters *inside* the flat
        scan, which is what keeps `top_k` filled from permitted candidates only. A metadata
        post-filter would instead search first and discard afterwards, silently returning fewer
        than `top_k` whenever forbidden chunks outrank permitted ones — the exact failure this
        design exists to avoid, and the one a "simplification" here would reintroduce.
        """
        ranges = self.permitted_ranges(until_chapter, until_time_seconds)
        if not ranges:
            return None
        if ranges == [(0, len(self.chunks))]:
            return None
        selectors = [faiss.IDSelectorRange(start, end) for start, end in ranges]
        if len(selectors) == 1:
            return selectors[0]
        combined = selectors[0]
        for selector in selectors[1:]:
            combined = faiss.IDSelectorOr(combined, selector)
        # Held so Python does not collect the operands while faiss still points at them.
        combined._operands = selectors
        return combined

    def permitted_count(self, until_chapter: int = 0, until_time_seconds: float = 0.0) -> int:
        """How many chunks this listener may see.

        Under `linear` this is `bisect_right`-derived and identical to the integer
        `permitted_cutoff` returned before the split — asserted by the existing suite. Under
        `episodic` it is the summed size of the permitted ranges. This is what `spoiler_filter`
        writes to state, what `AskResponse.chunks_visible` reports, and what `route_on_context`
        compares against to skip a pointless requery.
        """
        return sum(end - start for start, end in self.permitted_ranges(until_chapter, until_time_seconds))

    # The state key stays `permitted_cutoff` and so does this name, deliberately. Renaming the key
    # would touch 28 test sites, a public API field and the requery-skip router for no behaviour
    # change; "cutoff" is now a count rather than a prefix bound, which the docstring above says.
    permitted_cutoff = permitted_count

    def permits(self, position: int, until_chapter: int = 0, until_time_seconds: float = 0.0) -> bool:
        """Whether one stored position is inside the permitted region.

        Exists as its own method so a caller that needs to *check* a result never re-derives the
        rule from the count. Under `linear` this is exactly `position < count`, so nothing changes.
        Under `episodic` it is emphatically not: a prefix comparison against the count would still
        run, and would silently admit chunks the listener never played — permissive, not merely
        wrong, and invisible because a leaked chunk looks exactly like a correct answer.
        """
        return any(
            start <= position < end
            for start, end in self.permitted_ranges(until_chapter, until_time_seconds)
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        until_chapter: int = 0,
        until_time_seconds: float = 0.0,
    ) -> list[SearchHit]:
        if not self.chunks or top_k <= 0:
            return []

        permitted = self.permitted_count(until_chapter, until_time_seconds)
        if permitted <= 0:
            return []

        query = _as_query(query_vector, self.dimension)
        selector = self.permitted_selector(until_chapter, until_time_seconds)
        if selector is not None:
            scores, positions = self.index.search(
                query, min(top_k, permitted), params=faiss.SearchParameters(sel=selector)
            )
        else:
            scores, positions = self.index.search(query, min(top_k, permitted))

        hits = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            hits.append(SearchHit(chunk=self.chunks[position], score=float(score), position=int(position)))
        return hits

    def stats(self) -> dict:
        return {
            "vectors": len(self.chunks),
            "dimension": self.dimension,
            "embedding_model": self.model_name,
            "chapters": sorted({c.chapter_id for c in self.chunks}),
            "duration_seconds": self.chunks[-1].end_time if self.chunks else 0.0,
        }


def build_index(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    model_name: str,
    progress_mode: str = LINEAR,
) -> ContentIndex:
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    assert_retrieval_order(chunks, progress_mode)

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1] if len(vectors) else 384)
    if len(vectors):
        index.add(vectors)
    return ContentIndex(
        index=index,
        chunks=list(chunks),
        model_name=model_name,
        progress_mode=progress_mode,
    )


class SpoilerLeak(RuntimeError):
    """Raised when content outside the listener's permitted region reached the answer path.

    Deliberately fatal rather than fail-open. Everything else in this pipeline degrades — an
    unreachable model returns excerpts, an unparseable verdict keeps every chunk — because a
    worse answer beats no answer. This is the one failure where that trade runs backwards: the
    product promise is that a listener is not told what they have not heard, and a spoiler cannot
    be un-read. A 500 is recoverable; a leaked plot point is not.
    """


def assert_within_permitted_region(
    index: ContentIndex,
    chunks: Sequence[dict[str, Any]],
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
) -> None:
    """Last gate before an answer ships: every chunk behind it was one the listener may see.

    Takes a list of chunk dicts rather than reading graph state, for a reason that only becomes
    visible later: the tool-calling retrieval path never runs `context_assembly`, so its evidence
    arrives as tool-message artifacts instead of `context_chunks`. A version wired to that one
    state key would assert over an empty list on precisely the path it exists to guard, and pass.
    Keeping the predicate separate from where its input comes from is what makes that a change of
    caller rather than a rewrite.

    This duplicates work `search` already did, which is the point — it is a postcondition, and a
    postcondition that trusts the thing it checks is decoration. O(k) over ~5 dicts.
    """
    leaked = [
        chunk
        for chunk in chunks
        if not index.permits(int(chunk["position"]), until_chapter, until_time_seconds)
    ]
    if leaked:
        cutoff = index.permitted_cutoff(until_chapter, until_time_seconds)
        raise SpoilerLeak(
            f"{len(leaked)} chunk(s) outside the permitted region reached the answer: "
            f"positions {[int(c['position']) for c in leaked]} with cutoff {cutoff} "
            f"(until_chapter={until_chapter}, until_time_seconds={until_time_seconds})"
        )


def assert_retrieval_order(chunks: list[Chunk], progress_mode: str = LINEAR) -> None:
    """The ordering the in-scan filter depends on. Mode-aware, because the two modes differ here.

    Both modes require `chapter_id` non-decreasing, which is what makes each chapter a contiguous
    block of positions and therefore what makes the permitted region expressible as ranges at all.

    **`linear`** additionally requires `start_time` non-decreasing *globally*: timestamps are
    content-absolute, so a multi-file upload whose files each restart at zero must be offset during
    ingestion. A new chapter must start strictly later than the previous chunk; equal times are
    legal only within a chapter, where one long segment split across several chunks genuinely
    yields the same start_time for each.

    **`episodic`** requires `start_time` non-decreasing only *within* each chapter, because every
    episode restarts at 0:00. Applying the global rule here would reject correct podcast data — it
    is the assertion that makes episodic content raise on the old code, by design.

    Violating this does not raise at search time. It silently returns forbidden chunks, which is
    why it is checked at build time.
    """
    if progress_mode not in PROGRESS_MODES:
        raise ValueError(f"unknown progress_mode {progress_mode!r}; expected one of {PROGRESS_MODES}")

    for previous, current in zip(chunks, chunks[1:]):
        if current.chapter_id < previous.chapter_id:
            raise ValueError(
                f"chapter_id decreases at chunk {current.chunk_index} "
                f"({previous.chapter_id} -> {current.chapter_id}); chunks must be sorted"
            )
        advanced_chapter = current.chapter_id > previous.chapter_id

        if progress_mode == EPISODIC:
            # Only within a chapter. Across a boundary the clock legitimately goes backwards.
            if not advanced_chapter and current.start_time < previous.start_time:
                raise ValueError(
                    f"start_time decreases within chapter {current.chapter_id} at chunk "
                    f"{current.chunk_index} ({previous.start_time} -> {current.start_time})"
                )
            continue

        if current.start_time < previous.start_time or (
            advanced_chapter and current.start_time == previous.start_time
        ):
            raise ValueError(
                f"start_time does not advance at chunk {current.chunk_index} "
                f"({previous.start_time} -> {current.start_time}); timestamps must be "
                f"content-absolute, not per-file"
            )


def save_index(content_index: ContentIndex, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(content_index.index, str(directory / INDEX_FILENAME))
    payload = {
        "embedding_model": content_index.model_name,
        "dimension": content_index.dimension,
        # A property of the built index, not of the query: the timeline convention is baked into
        # the stored start_time values. Reclassifying an existing recording therefore needs a
        # re-ingest, not a flag flip — a mode change would reinterpret every timestamp it holds.
        "progress_mode": content_index.progress_mode,
        "chunks": [asdict(c) for c in content_index.chunks],
    }
    (directory / METADATA_FILENAME).write_text(json.dumps(payload, indent=2))


def load_index(directory: Path) -> ContentIndex:
    payload = json.loads((directory / METADATA_FILENAME).read_text())
    index = faiss.read_index(str(directory / INDEX_FILENAME))
    chunks = [Chunk(**item) for item in payload["chunks"]]

    if index.d != payload["dimension"]:
        raise ValueError(f"index dimension {index.d} != metadata {payload['dimension']}")
    if index.ntotal != len(chunks):
        raise ValueError(f"index holds {index.ntotal} vectors but metadata has {len(chunks)} chunks")

    return ContentIndex(
        index=index,
        chunks=chunks,
        model_name=payload["embedding_model"],
        # Absent in every sidecar written before this phase, and those are all linear by
        # definition, so the default is what keeps existing indexes loading unchanged.
        progress_mode=payload.get("progress_mode", LINEAR),
    )


def _as_query(vector: np.ndarray, dimension: int) -> np.ndarray:
    query = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
    if query.shape[1] != dimension:
        raise ValueError(f"query has {query.shape[1]} dimensions, index has {dimension}")
    return query
