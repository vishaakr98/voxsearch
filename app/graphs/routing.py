from __future__ import annotations

from app.settings import get_settings
from app.state.query_state import QueryState

FOUND = "found"
EMPTY = "empty"
ENOUGH = "enough"
REQUERY = "requery"
GIVE_UP = "give_up"
ACCEPT = "accept"
REGENERATE = "regenerate"
DISCLAIM = "disclaim"


def route_on_retrieval(state: QueryState) -> str:
    return FOUND if state.get("retrieved_chunks") else EMPTY


def route_on_context(state: QueryState) -> str:
    """Decides whether to answer, search again, or admit defeat.

    Retry budget is checked before the chunk count so an exhausted loop always terminates;
    LangGraph's recursion_limit would otherwise raise, which is a crash rather than a
    degraded answer.

    A requery is also skipped when retrieval already returned everything the listener is allowed
    to see: rewriting the query cannot surface a chunk that does not exist. Without this, a
    listener early in a book burns two rewrites on a region holding fewer chunks than
    min_relevant_chunks — measured against a one-chunk chapter, where top_k climbed to 13 for
    nothing.
    """
    settings = get_settings()
    relevant = state.get("relevant_chunks") or []
    if len(relevant) >= settings.min_relevant_chunks:
        return ENOUGH

    retrieved = len(state.get("retrieved_chunks") or [])
    permitted = state.get("permitted_cutoff", 0)
    exhausted_corpus = permitted > 0 and retrieved >= permitted

    if not exhausted_corpus and state.get("requery_count", 0) < settings.max_requeries:
        return REQUERY
    return ENOUGH if relevant else GIVE_UP


def route_on_answer(state: QueryState) -> str:
    """Accepts, regenerates, or ships with a disclaimer.

    Retries loop back to `generate` rather than to query analysis as the spec suggests: the
    failures this check finds (unsupported claims, invented citations, thin citation coverage)
    are generation faults, and regenerating costs one LLM call where re-running the pipeline
    costs four. Retrieval was not the problem.
    """
    settings = get_settings()
    results = state.get("self_check_results") or {}
    if results.get("skipped") or results.get("passed"):
        return ACCEPT
    if state.get("retry_count", 0) < settings.max_answer_retries:
        return REGENERATE
    return DISCLAIM
