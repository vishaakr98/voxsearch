"""LangChain interfaces over this project's own retrieval, without adopting its implementations.

The organising rule for the whole migration applies here most sharply: **adopt the interfaces, not
the defaults.** `langchain_community.vectorstores.FAISS` would take over index construction,
persistence and filtering — and its metadata post-filter silently returns fewer than `top_k`
results whenever forbidden chunks outrank permitted ones, which is the exact failure
`IDSelectorRange` avoids for free by filtering inside the flat scan. That is the headline
correctness property of this system, so the index stays ours and only the *surface* becomes
LangChain's.

What that buys: the retriever composes with LCEL, traces as a `retriever` run, and is the type
`ToolNode` expects — which is the only reason this module exists. On its own it changes no
behaviour, and the tests pin exactly that.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.nodes.embedding.embed import Embedder
from app.services.faiss_service import BookIndex, SearchHit


class VoxEmbeddings(Embeddings):
    """`Embeddings` over the existing `Embedder`, which stays the implementation.

    Delegation rather than replacement, for three reasons the interface has no room for:
    `.tokenizer` is borrowed by both the chunker and the context-budget counter, `.max_input_tokens`
    and `assert_within_input_limit()` enforce the 254-token guard that a real ingestion once tripped
    at chunk 148, and `.dimension` is what the index is validated against.

    `Embeddings` also returns `list[list[float]]`, so anything on the indexing path would pay a
    numpy round-trip for nothing — which is why `ingestion.py` keeps calling `encode_chunks()`
    directly and this wrapper serves the query side only. The round-trip is *lossless* (a float32
    value survives `.tolist()` and back exactly), and a test pins that, because if it were not
    then every score would shift in the last bits and the Phase 4 gate would be unmeetable.
    """

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._embedder.encode(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._embedder.encode([text])[0].tolist()


class BookRetriever(BaseRetriever):
    """`BaseRetriever` over one book's index. Renamed to `ContentRetriever` by Phase 0.5.

    **How the listener's progress arrives, and why it is the raw bounds.** `until_chapter` and
    `until_time_seconds` are declared per-call keyword arguments. Declaring them is what sets
    `_expects_other_args` on the subclass, so they reach `_get_relevant_documents` — but LangChain
    core drops unknown kwargs silently when a retriever is embedded in a chain, and its own
    docstrings admit the V1 retriever interface was broken here. That is tolerable *only* because
    the call site is direct (`faiss_search` invokes this retriever itself, never through a chain).
    If it ever stops being direct, the documented fallback is `configurable_fields()`, which
    survives chains by reading `config["configurable"]`.

    The failure mode if a kwarg is dropped is deliberately the mild one. Passing the **raw bounds**
    rather than a precomputed cutoff means a dropped kwarg searches the whole book — a
    retrieval-breadth bug — instead of handing `BookIndex.search` a permissive selector, which
    would be a spoiler leak. `BookIndex.search` computes the permitted region itself, from the
    bounds, in the one place allowed to. **Do not "simplify" this by passing a selector.**
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: BookIndex
    embeddings: VoxEmbeddings
    top_k: int = 10

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
        until_chapter: int = 0,
        until_time_seconds: float = 0.0,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        hits = self.index.search(
            vector,
            top_k=self.top_k if top_k is None else top_k,
            until_chapter=until_chapter,
            until_time_seconds=until_time_seconds,
        )
        return [hit_to_document(hit) for hit in hits]


def hit_to_document(hit: SearchHit) -> Document:
    """`SearchHit` to `Document`, carrying every field the pipeline reads downstream.

    `position` rides along because it is the index-order identity the spoiler postcondition
    re-checks against, and Phase 7's tool artifacts will need it for the same reason.
    """
    return Document(
        page_content=hit.chunk.text,
        metadata={
            "chapter_id": hit.chunk.chapter_id,
            "start_time": hit.chunk.start_time,
            "end_time": hit.chunk.end_time,
            "token_count": hit.chunk.token_count,
            "chunk_index": hit.chunk.chunk_index,
            "score": hit.score,
            "position": hit.position,
        },
    )


def doc_to_dict(document: Document) -> dict[str, Any]:
    """Back to the plain dict the graph keeps in state.

    State stays plain dicts rather than `Document`s: LangGraph checkpointers serialise state, so
    anything richer either fails to persist or binds the graph to in-process objects. Mirrors
    `faiss_search.hit_to_dict` exactly, and a test asserts the two agree key for key.
    """
    return {"text": document.page_content, **document.metadata}


def documents_to_dicts(documents: Sequence[Document]) -> list[dict[str, Any]]:
    return [doc_to_dict(document) for document in documents]
