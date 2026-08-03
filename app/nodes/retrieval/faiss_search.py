from __future__ import annotations

from dataclasses import asdict
from typing import Any

from app.graphs.states import QueryState
from app.nodes.embedding.embed import Embedder
from app.nodes.retrieval.query_analysis import DEFAULT_TOP_K
from app.nodes.retrieval.spoiler_filter import IndexProvider
from app.services.faiss_service import SearchHit


def make_faiss_search(embedder: Embedder, index_provider: IndexProvider):
    """Embeds the query with the same model that built the index and searches it.

    Hits are flattened to plain dicts before entering state: LangGraph checkpointers
    serialise state, so dataclasses and numpy arrays would either fail to persist or bind
    the graph to in-process objects.
    """

    def faiss_search(state: QueryState) -> dict:
        index = index_provider(state["book_id"])
        query_vector = embedder.encode([state.get("search_query") or state["query"]])[0]
        hits = index.search(
            query_vector,
            top_k=state.get("top_k", DEFAULT_TOP_K),
            until_chapter=state.get("until_chapter", 0),
            until_time_seconds=state.get("until_time_seconds", 0.0),
        )
        return {"retrieved_chunks": [hit_to_dict(hit) for hit in hits]}

    return faiss_search


def hit_to_dict(hit: SearchHit) -> dict[str, Any]:
    return {**asdict(hit.chunk), "score": hit.score, "position": hit.position}
