from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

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


class BookIndex:
    """Exact inner-product index over normalised vectors, ordered so that spoiler
    filtering is a contiguous prefix.

    Chunks are stored in (chapter_id, start_time) order and both keys are required to be
    non-decreasing across the whole book. Everything a listener is permitted to see is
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


def build_index(chunks: list[Chunk], embeddings: np.ndarray, model_name: str) -> BookIndex:
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    assert_retrieval_order(chunks)

    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1] if len(vectors) else 384)
    if len(vectors):
        index.add(vectors)
    return BookIndex(index=index, chunks=list(chunks), model_name=model_name)


def assert_retrieval_order(chunks: list[Chunk]) -> None:
    """Both spoiler dimensions must be non-decreasing for the prefix filter to be correct.

    start_time is checked globally, not per chapter: multi-file uploads whose timestamps
    restart at zero for each file must be offset into book-absolute time during ingestion.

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
                f"book-absolute, not per-file"
            )


def save_index(book_index: BookIndex, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(book_index.index, str(directory / INDEX_FILENAME))
    payload = {
        "embedding_model": book_index.model_name,
        "dimension": book_index.dimension,
        "chunks": [asdict(c) for c in book_index.chunks],
    }
    (directory / METADATA_FILENAME).write_text(json.dumps(payload, indent=2))


def load_index(directory: Path) -> BookIndex:
    payload = json.loads((directory / METADATA_FILENAME).read_text())
    index = faiss.read_index(str(directory / INDEX_FILENAME))
    chunks = [Chunk(**item) for item in payload["chunks"]]

    if index.d != payload["dimension"]:
        raise ValueError(f"index dimension {index.d} != metadata {payload['dimension']}")
    if index.ntotal != len(chunks):
        raise ValueError(f"index holds {index.ntotal} vectors but metadata has {len(chunks)} chunks")

    return BookIndex(index=index, chunks=chunks, model_name=payload["embedding_model"])


def _as_query(vector: np.ndarray, dimension: int) -> np.ndarray:
    query = np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
    if query.shape[1] != dimension:
        raise ValueError(f"query has {query.shape[1]} dimensions, index has {dimension}")
    return query
