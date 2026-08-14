"""The two accumulating reducers, and why separating the class from its import breaks them.

`app/state/query_state.py:1` is `from __future__ import annotations`, so every annotation on
`QueryState` is a *string* at runtime. LangGraph resolves `Annotated[list[str], operator.add]`
by calling `get_type_hints` against the defining module's globals — which is where `operator`
happens to be imported (`query_state.py:3`).

The failure mode this guards is specific and silent: move `QueryState` to a module that does not
import `operator` under that name, or split the reducers into a helper module, and
`get_type_hints` raises or resolves to something without the metadata. LangGraph then treats the
channel as last-write-wins. No exception, no warning — `errors` just reports one warning instead
of three, and `requery_history` loses every rewrite but the last.

Both a declarative and a behavioural assertion, because either alone is insufficient: the
metadata can be present while LangGraph fails to use it, and a one-node graph accumulates
correctly under both semantics.
"""

import operator
import typing
from typing import get_type_hints

from langgraph.graph import END, START, StateGraph

from app.state.query_state import QueryState, new_query_state

ACCUMULATING = ("errors", "requery_history")


def test_operator_is_resolvable_from_the_module_that_defines_the_state():
    """The precondition. If this fails, `get_type_hints` cannot see `operator.add` and everything
    below is meaningless."""
    import app.state.query_state as states

    assert states.__dict__.get("operator") is operator
    assert get_type_hints(QueryState, include_extras=True)


def test_exactly_these_two_fields_declare_an_accumulating_reducer():
    hints = get_type_hints(QueryState, include_extras=True)
    reduced = {
        name
        for name, hint in hints.items()
        if operator.add in getattr(hint, "__metadata__", ())
    }
    assert reduced == set(ACCUMULATING)


def test_the_reducer_survives_the_stringified_annotation():
    """`hint.__origin__` for `Annotated[list[str], operator.add]` is `list[str]`, the full
    generic alias, not bare `list` — verified against HEAD; `typing.get_origin` on that alias is
    what unwraps to `list`. Caught here rather than trusted from a design doc."""
    hints = get_type_hints(QueryState, include_extras=True)
    for name in ACCUMULATING:
        hint = hints[name]
        assert hint.__metadata__ == (operator.add,), name
        assert typing.get_origin(hint.__origin__) is list, name


def test_both_reducers_accumulate_across_two_nodes():
    """Behavioural, and it needs two nodes. One node cannot distinguish append from overwrite."""
    graph = StateGraph(QueryState)
    graph.add_node("first", lambda state: {"errors": ["one"], "requery_history": ["a"]})
    graph.add_node("second", lambda state: {"errors": ["two"], "requery_history": ["b"]})
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    final = graph.compile().invoke(new_query_state("q", "b"))
    assert final["errors"] == ["one", "two"]
    assert final["requery_history"] == ["a", "b"]


def test_an_unreduced_field_still_overwrites():
    """The control. Without it, a graph where *every* channel accumulated would pass the test
    above while being just as broken."""
    graph = StateGraph(QueryState)
    graph.add_node("first", lambda state: {"answer": "first"})
    graph.add_node("second", lambda state: {"answer": "second"})
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    assert graph.compile().invoke(new_query_state("q", "b"))["answer"] == "second"


def test_both_reducers_accumulate_through_the_real_graph(embedder, index_provider):
    """The end-to-end version: the requery loop is the only path that writes
    `requery_history` twice, and it is a backward edge, so this is also the pin that the loop's
    accumulated history survives compilation.

    Uses the Kessel fixture, not the 4-chunk stub book: `route_on_context`'s corpus-exhaustion
    guard (query_graph.py's `exhausted_corpus` check) stops the loop after one requery once
    `top_k` widens past the whole stub book, so a real second requery needs a corpus the widened
    top_k does not exhaust — the same reason `test_requery_loop_runs_and_terminates` in
    test_query_graph.py reaches for these same fixtures rather than a stub.
    """
    from app.graphs.query_graph import build_query_graph
    from app.nodes.retrieval.requery import RewrittenQuery
    from tests.conftest import ScriptedLLM, label_every_excerpt

    llm = ScriptedLLM(
        handlers={
            "RelevanceVerdicts": label_every_excerpt("irrelevant"),
            "RewrittenQuery": RewrittenQuery(query="lamp keeper name"),
        }
    )
    graph = build_query_graph(embedder, index_provider, llm=llm, rerank=True)
    final = graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))

    assert final["requery_count"] == 2
    assert final["requery_history"] == ["lamp keeper name", "lamp keeper name"]


def test_new_query_state_seeds_both_reduced_lists():
    """A reduced channel seeded to None instead of [] raises inside operator.add on the first
    write, so the seeding is load-bearing."""
    state = new_query_state("q", "b")
    assert state["errors"] == []
    assert state["requery_history"] == []
    assert state["requery_count"] == 0
    assert state["retry_count"] == 0


def test_the_state_declares_exactly_these_twenty_six_fields():
    """Deliberately over-pinned. A field silently lost during a file move is invisible: nodes
    write it, LangGraph accepts unknown-but-declared keys, and it just stops being threaded."""
    assert set(get_type_hints(QueryState, include_extras=True)) == {
        "query", "book_id", "until_chapter", "until_time_seconds",
        "session_id", "user_email",
        "query_type", "query_scope", "top_k",
        "permitted_cutoff", "total_chunks",
        "search_query", "retrieved_chunks", "relevant_chunks", "dropped_chunks",
        "requery_history",
        "assembled_context", "context_chunks", "answer", "generated", "audio_references",
        "self_check_results", "check_feedback",
        "errors", "requery_count", "retry_count",
    }
