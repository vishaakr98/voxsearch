from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from app.nodes.chunking.chunk import Chunk

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    position: int


class ContentIndex:
    """Exact inner-product index over normalised vectors, ordered so that spoiler
    filtering is a contiguous prefix.

    Chunks are stored in (chapter_id, start_time) order and both keys are required to be
    non-decreasing across the whole recording. Everything a listener is permitted to see is
    therefore positions [0, cutoff), which FAISS can restrict with an IDSelectorRange at
    no measurable cost. Violating the ordering does not raise at search time, it silently
    returns forbidden chunks, so it is asserted at build time instead.
    """

    def __init__(self, index: faiss.Index, chunks: list[Chunk], model_name: str) -> None:
        self.index = index
        self.chunks = chunks
        self.model_name = model_name
        self._chapters = [c.chapter_id for c in chunks]
        self._starts = [c.start_time for c in chunks]

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dimension(self) -> int:
        return self.index.d

    def permitted_cutoff(self, until_chapter: int = 0, until_time_seconds: float = 0.0) -> int:
        cutoff = len(self.chunks)
        if until_chapter > 0:
            cutoff = min(cutoff, bisect_right(self._chapters, until_chapter))
        if until_time_seconds > 0:
            cutoff = min(cutoff, bisect_right(self._starts, until_time_seconds))
        return cutoff

    def permits(self, position: int, until_chapter: int = 0, until_time_seconds: float = 0.0) -> bool:
        """Whether one stored position is inside the permitted region.

        The same question `permitted_cutoff` answers, asked one chunk at a time. It exists as its
        own method so callers that need to *check* a result never re-derive the rule from the
        integer — today "inside the region" and "below the cutoff" are the same statement, and
        they stop being the same the moment permission is a set rather than a prefix (a listener
        part-way through a podcast series has heard episodes 1, 2 and 5). A comparison written
        against the cutoff would still run then, and would silently admit every chunk of episodes
        3 and 4. Asking the index keeps that a one-method change.
        """
        return 0 <= position < self.permitted_cutoff(until_chapter, until_time_seconds)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        until_chapter: int = 0,
        until_time_seconds: float = 0.0,
    ) -> list[SearchHit]:
        if not self.chunks or top_k <= 0:
            return []

        cutoff = self.permitted_cutoff(until_chapter, until_time_seconds)
        if cutoff <= 0:
            return []

        query = _as_query(query_vector, self.dimension)
        if cutoff < len(self.chunks):
            selector = faiss.IDSelectorRange(0, cutoff)
            scores, positions = self.index.search(
                query, min(top_k, cutoff), params=faiss.SearchParameters(sel=selector)
            )
        else:
            scores, positions = self.index.search(query, min(top_k, cutoff))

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


def build_index(chunks: list[Chunk], embeddings: np.ndarray, model_name: str) -> ContentIndex:
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    assert_retrieval_order(chunks)

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1] if len(vectors) else 384)
    if len(vectors):
        index.add(vectors)
    return ContentIndex(index=index, chunks=list(chunks), model_name=model_name)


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


def assert_retrieval_order(chunks: list[Chunk]) -> None:
    """Both spoiler dimensions must be non-decreasing for the prefix filter to be correct.

    start_time is checked globally, not per chapter: multi-file uploads whose timestamps
    restart at zero for each file must be offset into recording-absolute time during ingestion.

    A new chapter must start strictly later than the previous chunk. Equal times are only
    legal within a chapter, where one long segment split across several chunks genuinely
    yields the same start_time for each.
    """
    for previous, current in zip(chunks, chunks[1:]):
        if current.chapter_id < previous.chapter_id:
            raise ValueError(
                f"chapter_id decreases at chunk {current.chunk_index} "
                f"({previous.chapter_id} -> {current.chapter_id}); chunks must be sorted"
            )
        advanced_chapter = current.chapter_id > previous.chapter_id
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

    return ContentIndex(index=index, chunks=chunks, model_name=payload["embedding_model"])


def _as_query(vector: np.ndarray, dimension: int) -> np.ndarray:
    query = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
    if query.shape[1] != dimension:
        raise ValueError(f"query has {query.shape[1]} dimensions, index has {dimension}")
    return query
