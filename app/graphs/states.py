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


# ---------------------------------------------------------------------------- turn scope
#
# **The subtlest hazard a checkpointer introduces, and neither half of it raises.**
#
# A checkpointer makes state survive between turns on one thread, which is the point. Two
# consequences follow that nothing warns you about:
#
#   1. `Annotated[list, operator.add]` channels **accumulate across turns**. Verified: the same
#      graph invoked three times on one thread reports its one warning three times. Turn 5 would
#      hand the caller turn 1's `warnings`.
#   2. Unset `NotRequired` keys **persist**. Verified: turn 3 begins holding turn 2's
#      `search_query`, so `faiss_search` would search the previous question before this turn's
#      analysis had run. Silently, and with plausible-looking results.
#
# So every key must be classified, and `new_turn_state` must reset the turn-scoped ones explicitly
# — reducer channels wrapped in `Overwrite([])`, because assigning `[]` to a reducer *appends* it.
#
# The classification is asserted rather than trusted: a test compares these tuples against the
# TypedDict's own annotations, so a newly added key cannot be added without deciding which it is.
# Same discipline as `assert_retrieval_order` — make the invariant fail loudly at test time rather
# than silently at runtime.

CONVERSATION_SCOPED: tuple[str, ...] = (
    # Identity of the conversation itself. Constant for every turn on a thread.
    "content_id",
    "session_id",
    "user_email",
)

TURN_SCOPED: tuple[str, ...] = (
    # This turn's question and the listener's progress *at the time they asked it*. Progress is
    # turn-scoped on purpose: a listener who rewinds must not be served the region they had when
    # they were further ahead.
    "query",
    "until_chapter",
    "until_time_seconds",
    # Everything derived from that question.
    "query_type",
    "query_scope",
    "top_k",
    "permitted_cutoff",
    "total_chunks",
    "search_query",
    "retrieved_chunks",
    "relevant_chunks",
    "dropped_chunks",
    "requery_history",
    "assembled_context",
    "context_chunks",
    "answer",
    "generated",
    "audio_references",
    "self_check_results",
    "check_feedback",
    "errors",
    "requery_count",
    "retry_count",
)

# The two reducer channels. Assigning `[]` to one of these appends an empty list rather than
# replacing the contents, which is exactly the trap — the reset has to say so explicitly.
REDUCER_KEYS: tuple[str, ...] = ("errors", "requery_history")


def new_turn_state(
    query: str,
    content_id: str,
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
    **extra: Any,
) -> QueryState:
    """A fresh turn on an existing thread: every turn-scoped key reset, conversation keys left.

    Use this instead of `new_query_state` whenever a `thread_id` is in play. `new_query_state` is
    correct for a single-shot invoke with no checkpointer, where there is no previous turn to leak
    from — and it stays, because ~20 tests and three fixtures call the graph bare.

    The resets are explicit rather than derived from "everything not conversation-scoped", so that
    adding a state key is a decision rather than an accident: the classification test fails until
    the new key appears in one of the two tuples.
    """
    from langgraph.types import Overwrite

    state = new_query_state(query, content_id, until_chapter, until_time_seconds)
    for key in TURN_SCOPED:
        if key in REDUCER_KEYS:
            state[key] = Overwrite([])  # type: ignore[literal-required]
        elif key not in state:
            # A scalar left unset would persist from the previous turn; None is what every reader
            # already treats as "not set this turn".
            state[key] = None  # type: ignore[literal-required]
    state.update(extra)  # type: ignore[typeddict-item]
    return state
