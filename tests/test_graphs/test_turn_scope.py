"""Multi-turn state, and the two ways it leaks that nothing warns you about.

A checkpointer makes state survive between turns on one thread. That is the feature, and it is also
two silent bugs:

- reducer channels **accumulate across turns**, so turn five reports turn one's warnings;
- unset `NotRequired` keys **persist**, so turn three begins holding turn two's `search_query` and
  searches the previous question before this turn's analysis has run.

Neither raises. Both produce plausible-looking output. So the classification of every state key is
asserted here rather than trusted, in the same spirit as `assert_retrieval_order` — the invariant
fails loudly at test time instead of quietly at runtime.
"""

from typing import get_type_hints

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.graphs.states import (
    CONVERSATION_SCOPED,
    REDUCER_KEYS,
    TURN_SCOPED,
    QueryState,
    new_query_state,
    new_turn_state,
)


# ------------------------------------------------------------------ the classification invariant


def test_every_state_key_is_classified():
    """**The guard that makes the rest of this maintainable.**

    A newly added state key cannot be added without deciding whether it belongs to the turn or the
    conversation, because this fails until it appears in one of the two tuples. Without it the
    default for a new key is "persists silently across turns", which is the wrong default for all
    but three of the twenty-four keys here.
    """
    declared = set(get_type_hints(QueryState))
    classified = set(TURN_SCOPED) | set(CONVERSATION_SCOPED)

    assert declared - classified == set(), "unclassified state key(s); add to TURN_ or CONVERSATION_"
    assert classified - declared == set(), "classified key(s) that no longer exist on QueryState"


def test_the_two_scopes_do_not_overlap():
    assert set(TURN_SCOPED) & set(CONVERSATION_SCOPED) == set()


def test_the_listeners_progress_is_turn_scoped():
    """A listener who rewinds must not be served the region they had when they were further ahead.
    Treating progress as conversation-scoped would be a spoiler leak on the rewind."""
    assert "until_chapter" in TURN_SCOPED
    assert "until_time_seconds" in TURN_SCOPED
    assert "until_chapter" not in CONVERSATION_SCOPED


def test_content_identity_is_conversation_scoped():
    assert "content_id" in CONVERSATION_SCOPED


# ------------------------------------------------------------------ the reset itself


def test_a_new_turn_resets_every_turn_scoped_key():
    state = new_turn_state("q", "kessel")
    for key in TURN_SCOPED:
        assert key in state, f"{key} is turn-scoped but not reset by new_turn_state"


def test_reducer_channels_are_wrapped_rather_than_assigned():
    """Assigning `[]` to an `operator.add` channel **appends** it. The reset has to say Overwrite
    explicitly, and this is the assertion that catches someone 'simplifying' it back."""
    from langgraph.types import Overwrite

    state = new_turn_state("q", "kessel")
    for key in REDUCER_KEYS:
        assert isinstance(state[key], Overwrite), f"{key} must be Overwrite, not a bare list"


def test_new_query_state_is_left_alone_for_single_shot_use():
    """~20 tests and three fixtures invoke the graph bare, with no thread and no previous turn to
    leak from. Changing that signature was never necessary and would have been the larger risk."""
    state = new_query_state("q", "kessel")
    assert state["errors"] == []
    assert "search_query" not in state


# ------------------------------------------------------------------ against a real checkpointer


@pytest.fixture
def threaded(embedder, index_provider, scripted_llm):
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(
        embedder, index_provider, llm=scripted_llm, checkpointer=InMemorySaver()
    )


CONFIG = {"configurable": {"thread_id": "kessel:session-1"}}


def test_turn_two_does_not_report_turn_ones_warnings(embedder, index_provider):
    """The headline leak, and it needs a model that fails the same way every turn to be visible.

    Comparing counts alone cannot tell "inherited turn 1's warning" from "produced its own": both
    give turn 2 a non-empty list. A stand-in that answers no structured schema appends the *same*
    fail-open string on every turn, so without `Overwrite` turn 2 carries two copies of it and
    turn 3 three. Duplication is the signature of the bug.
    """
    from app.graphs.query_graph import build_query_graph
    from tests.conftest import RecordingFakeChat

    graph = build_query_graph(
        embedder, index_provider, llm=RecordingFakeChat(), checkpointer=InMemorySaver()
    )
    first = graph.invoke(new_turn_state("Who was the keeper?", "kessel-point"), config=CONFIG)
    second = graph.invoke(new_turn_state("What happened next?", "kessel-point"), config=CONFIG)
    third = graph.invoke(new_turn_state("And then?", "kessel-point"), config=CONFIG)

    assert first["errors"], "the stand-in should fail open and record a warning"

    # **Duplication is the signature, not the count.** Different questions legitimately produce
    # different warnings — turn 2 here also disclaims, which turn 1 did not — so comparing lengths
    # would fail for a correct implementation. What accumulation looks like is the *same* fail-open
    # string appearing twice in one turn's list, and three times by turn three.
    for turn, final in enumerate((first, second, third), start=1):
        assert len(final["errors"]) == len(set(final["errors"])), (
            f"turn {turn} carries a duplicated warning, which is what cross-turn "
            f"accumulation looks like: {final['errors']}"
        )

    repeated = "llm query analysis unavailable; used rule-based classifier"
    assert third["errors"].count(repeated) == 1, (
        "the fail-open warning fires on every turn; without Overwrite turn 3 would hold three "
        f"copies of it: {third['errors']}"
    )


def test_turn_two_does_not_search_turn_ones_query(threaded):
    """The quieter leak: `search_query` is NotRequired, so an unset key persists and
    `faiss_search` would search the previous question before this turn's analysis ran."""
    threaded.invoke(new_turn_state("Who was the keeper?", "kessel-point"), config=CONFIG)
    second = threaded.invoke(
        new_turn_state("What happened to the Marianne?", "kessel-point"), config=CONFIG
    )

    assert "keeper" not in (second.get("search_query") or "").lower()


def test_a_listener_who_rewinds_is_served_their_new_position(threaded):
    """Progress is turn-scoped, and this is why. Asked at chapter 3 then again at chapter 1, the
    second answer must respect chapter 1 — inheriting the earlier, wider region would be a spoiler
    leak produced by the memory feature itself."""
    threaded.invoke(
        new_turn_state("Summarise the story.", "kessel-point", until_chapter=3), config=CONFIG
    )
    rewound = threaded.invoke(
        new_turn_state("What happens?", "kessel-point", until_chapter=1), config=CONFIG
    )

    for chunk in rewound.get("retrieved_chunks") or []:
        assert chunk["chapter_id"] <= 1, "the rewind was served the earlier, wider region"


def test_two_threads_do_not_see_each_other(threaded):
    other = {"configurable": {"thread_id": "kessel:session-2"}}
    threaded.invoke(new_turn_state("Who was the keeper?", "kessel-point"), config=CONFIG)
    fresh = threaded.invoke(new_turn_state("Who was the keeper?", "kessel-point"), config=other)

    assert fresh["requery_count"] == 0


# ------------------------------------------------------------------ the None default


def test_the_graph_still_compiles_without_a_checkpointer(embedder, index_provider):
    """**Load-bearing.** A checkpointer makes `thread_id` mandatory and a bare invoke raises, so
    the default has to stay None or ~20 tests and three fixtures break at once."""
    from app.graphs.query_graph import build_query_graph

    graph = build_query_graph(embedder, index_provider)
    final = graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))
    assert final["answer"]


def test_a_checkpointed_graph_requires_a_thread(threaded):
    with pytest.raises(ValueError, match="[Cc]heckpointer requires"):
        threaded.invoke(new_query_state("Who was the keeper?", "kessel-point"))
