from __future__ import annotations

import operator
from typing import Annotated, Any, NotRequired, TypedDict


class QueryState(TypedDict):
    """State threaded through the query graph.

    Nodes return only the keys they changed and LangGraph merges the result, so a key is
    overwritten unless its annotation says otherwise. `errors` is annotated with
    operator.add specifically so that warnings from several nodes accumulate instead of
    each node erasing the previous one's.

    Only inputs are required. Later fields are filled in as the graph progresses, which
    keeps a partially-run state a valid state — necessary for streaming and for resuming
    from a checkpoint.
    """

    query: str
    content_id: str
    until_chapter: int
    until_time_seconds: float

    session_id: NotRequired[str]
    user_email: NotRequired[str]

    query_type: NotRequired[str]
    query_scope: NotRequired[str]
    top_k: NotRequired[int]

    permitted_cutoff: NotRequired[int]
    total_chunks: NotRequired[int]

    # search_query is what FAISS is queried with; `query` stays the user's original wording so
    # the generator answers the question that was actually asked.
    search_query: NotRequired[str]
    retrieved_chunks: NotRequired[list[dict[str, Any]]]
    relevant_chunks: NotRequired[list[dict[str, Any]]]
    dropped_chunks: NotRequired[int]
    requery_history: Annotated[list[str], operator.add]

    assembled_context: NotRequired[str]
    context_chunks: NotRequired[list[dict[str, Any]]]
    answer: NotRequired[str]
    generated: NotRequired[bool]
    audio_references: NotRequired[list[dict[str, Any]]]
    self_check_results: NotRequired[dict[str, Any]]
    check_feedback: NotRequired[str]

    errors: Annotated[list[str], operator.add]
    requery_count: NotRequired[int]
    retry_count: NotRequired[int]


def new_query_state(
    query: str,
    content_id: str,
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
    **extra: Any,
) -> QueryState:
    state: QueryState = {
        "query": query,
        "content_id": content_id,
        "until_chapter": until_chapter,
        "until_time_seconds": until_time_seconds,
        "errors": [],
        "requery_history": [],
        "requery_count": 0,
        "retry_count": 0,
    }
    state.update(extra)  # type: ignore[typeddict-item]
    return state
