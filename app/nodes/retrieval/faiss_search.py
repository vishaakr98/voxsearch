from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.graphs.states import QueryState
from app.nodes.embedding.embed import Embedder
from app.nodes.retrieval.query_analysis import DEFAULT_TOP_K
from app.nodes.retrieval.spoiler_filter import IndexProvider
from app.services.faiss_service import SearchHit
from app.services.langchain_adapters import ContentRetriever, VoxEmbeddings, documents_to_dicts


def make_faiss_search(embedder: Embedder, index_provider: IndexProvider):
    """Retrieves through a `BaseRetriever` over this recording's index.

    Hits are flattened to plain dicts before entering state: LangGraph checkpointers
    serialise state, so dataclasses and numpy arrays would either fail to persist or bind
    the graph to in-process objects.

    The retriever is constructed per call rather than cached. The plan suggested a
    `Services.retriever_for` factory mirroring `index_for`'s LRU, but that LRU exists to avoid
    re-reading FAISS from disk — a retriever is a thin wrapper holding a reference to an index
    that cache has *already* returned, so caching it would cache nothing and add a second
    invalidation path to get wrong.

    The raw bounds are forwarded, never a computed cutoff: `BookIndex.search` is the single place
    allowed to derive the permitted region. See `BookRetriever` for why that choice is what keeps
    a dropped kwarg a retrieval-breadth bug rather than a spoiler leak.
    """
    embeddings = VoxEmbeddings(embedder)

    def faiss_search(state: QueryState) -> dict:
        retriever = ContentRetriever(
            index=index_provider(state["content_id"]),
            embeddings=embeddings,
            top_k=state.get("top_k", DEFAULT_TOP_K),
        )
        documents = retriever.invoke(
            state.get("search_query") or state["query"],
            until_chapter=state.get("until_chapter", 0),
            until_time_seconds=state.get("until_time_seconds", 0.0),
        )
        return {"retrieved_chunks": documents_to_dicts(documents)}

    return faiss_search


def hit_to_dict(hit: SearchHit) -> dict[str, Any]:
    return {**asdict(hit.chunk), "score": hit.score, "position": hit.position}
