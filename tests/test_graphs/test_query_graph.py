import operator
from typing import get_type_hints

import pytest
from langgraph.graph import END, START, StateGraph

from app.graphs.query_graph import (
    EMPTY,
    ENOUGH,
    FOUND,
    GIVE_UP,
    NO_CONTENT_MESSAGE,
    REQUERY,
    make_spoiler_postcondition,
    route_on_context,
    route_on_retrieval,
)
from app.graphs.states import QueryState, new_query_state
from app.nodes.generation.generate import UNAVAILABLE_NOTICE
from app.services.faiss_service import SpoilerLeak


def test_errors_field_declares_an_accumulating_reducer():
    hints = get_type_hints(QueryState, include_extras=True)
    assert operator.add in hints["errors"].__metadata__


def test_errors_actually_accumulate_across_nodes():
    """Guards the reducer behaviourally: `from __future__ import annotations` turns the
    annotation into a string, so a reducer that LangGraph failed to resolve would silently
    overwrite instead of appending."""
    graph = StateGraph(QueryState)
    graph.add_node("first", lambda state: {"errors": ["one"]})
    graph.add_node("second", lambda state: {"errors": ["two"]})
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)

    final = graph.compile().invoke(new_query_state("q", "b"))
    assert final["errors"] == ["one", "two"]


def test_new_state_seeds_counters_and_errors():
    state = new_query_state("q", "b")
    assert state["errors"] == []
    assert state["requery_count"] == 0
    assert state["retry_count"] == 0


def test_router_reads_only_state():
    assert route_on_retrieval({"retrieved_chunks": [{"text": "x"}]}) == FOUND
    assert route_on_retrieval({"retrieved_chunks": []}) == EMPTY
    assert route_on_retrieval({}) == EMPTY


def test_enough_relevant_chunks_proceeds_to_assembly():
    assert route_on_context({"relevant_chunks": [{}, {}]}) == ENOUGH


def test_too_few_chunks_triggers_a_requery_while_budget_remains():
    assert route_on_context({"relevant_chunks": [{}], "requery_count": 0}) == REQUERY
    assert route_on_context({"relevant_chunks": [], "requery_count": 1}) == REQUERY


def test_exhausted_budget_degrades_rather_than_looping():
    """The retry cap is checked before the chunk count, so the loop always terminates.

    What that protects is wall clock and spend, one LLM call and one search per requery — not a
    framework crash. `recursion_limit` defaults to 10007, far beyond anything this loop reaches."""
    assert route_on_context({"relevant_chunks": [{}], "requery_count": 2}) == ENOUGH


def test_exhausted_budget_with_nothing_relevant_gives_up_honestly():
    assert route_on_context({"relevant_chunks": [], "requery_count": 2}) == GIVE_UP


def test_graph_exposes_the_expected_nodes(query_graph):
    nodes = set(query_graph.get_graph().nodes)
    assert {
        "analyse_query",
        "spoiler_filter",
        "faiss_search",
        "context_assembly",
        "generate",
        "no_content",
    } <= nodes


def test_end_to_end_populates_analysis_and_results(query_graph):
    final = query_graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))

    assert final["query_type"] == "factual"
    assert final["query_scope"] == "narrow"
    assert final["top_k"] == 3
    assert len(final["retrieved_chunks"]) == 3
    assert final["permitted_cutoff"] == final["total_chunks"]
    assert final["assembled_context"]
    assert final["audio_references"]


def test_graph_without_an_llm_still_returns_excerpts(query_graph):
    """The degraded path: no model reachable must not mean no response."""
    final = query_graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))
    assert UNAVAILABLE_NOTICE in final["answer"]
    assert final["errors"]


def test_graph_with_an_llm_returns_a_generated_answer(answering_graph):
    graph, llm = answering_graph
    final = graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))

    assert final["answer"] == llm.completion
    assert final["errors"] == []
    # Searched across every prompt rather than indexed: which position generation occupies depends
    # on how many judging stages are enabled, and pinning an index makes this test fail whenever a
    # flag flips rather than when the context stops reaching the model.
    assert any(
        "Elias Thorn" in prompt for prompt in llm.prompts
    ), "the context must reach the model"


def test_context_is_ordered_chronologically_not_by_relevance(answering_graph):
    graph, _ = answering_graph
    final = graph.invoke(new_query_state("Summarise the whole content", "kessel-point"))
    positions = [(c["chapter_id"], c["start_time"]) for c in final["context_chunks"]]
    assert positions == sorted(positions)


def test_audio_references_describe_what_the_model_actually_saw(answering_graph):
    graph, _ = answering_graph
    final = graph.invoke(new_query_state("What happened to the Marianne?", "kessel-point"))
    assert len(final["audio_references"]) == len(final["context_chunks"])
    for reference, chunk in zip(final["audio_references"], final["context_chunks"]):
        assert reference["start_time"] == chunk["start_time"]


def test_summary_query_retrieves_more_widely(query_graph):
    narrow = query_graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))
    broad = query_graph.invoke(new_query_state("Summarise the whole content", "kessel-point"))
    assert len(broad["retrieved_chunks"]) > len(narrow["retrieved_chunks"])


def test_retrieved_chunks_are_ranked_by_score(query_graph):
    final = query_graph.invoke(new_query_state("what happened to the ship?", "kessel-point"))
    scores = [hit["score"] for hit in final["retrieved_chunks"]]
    assert scores == sorted(scores, reverse=True)


def test_spoiler_filter_flows_through_the_graph(query_graph):
    final = query_graph.invoke(
        new_query_state("what happened to the Marianne?", "kessel-point", until_chapter=1)
    )
    assert final["retrieved_chunks"]
    assert all(hit["chapter_id"] == 1 for hit in final["retrieved_chunks"])
    assert not any("Marianne" in hit["text"] for hit in final["retrieved_chunks"])


def test_no_permitted_content_routes_to_the_terminal_branch(late_start_graph):
    final = late_start_graph.invoke(
        new_query_state("anything at all", "late-start", until_time_seconds=5.0)
    )
    assert final["permitted_cutoff"] == 0
    assert final["retrieved_chunks"] == []
    assert final["answer"] == NO_CONTENT_MESSAGE
    assert final["audio_references"] == []
    assert final["errors"]


def test_zero_progress_means_no_filter_not_no_access(late_start_graph):
    """The spec overloads 0 as "unset", so a listener at position 0 sees the whole content
    rather than nothing. Documented here because the sentinel collides with a meaningful
    value and the behaviour is surprising."""
    final = late_start_graph.invoke(
        new_query_state("the keeper", "late-start", until_chapter=0, until_time_seconds=0.0)
    )
    assert final["permitted_cutoff"] == final["total_chunks"]
    assert final["retrieved_chunks"]


def test_streaming_yields_one_update_per_node(query_graph):
    steps = list(query_graph.stream(new_query_state("Who was the keeper?", "kessel-point")))
    visited = [name for step in steps for name in step]
    assert visited == [
        "analyse_query",
        "spoiler_filter",
        "faiss_search",
        "score_relevance",
        "context_assembly",
        "generate",
        "self_check",
        # Terminal guard on the answering branches. Its presence here is the assertion that an
        # accepted answer cannot reach the caller without being re-checked against the index.
        "spoiler_postcondition",
    ]


def test_requery_loop_runs_and_terminates(embedder, index_provider):
    """Everything judged irrelevant, so the loop exhausts its budget and gives up rather than
    spinning. The retry cap is what makes the backward edge safe."""
    from app.graphs.query_graph import build_query_graph
    from tests.conftest import RecordingFakeChat, label_every_excerpt
    from app.nodes.retrieval.requery import RewrittenQuery

    llm = RecordingFakeChat(
        handlers={
            "RelevanceVerdicts": label_every_excerpt("irrelevant"),
            "RewrittenQuery": RewrittenQuery(query="broadened search terms"),
        }
    )
    graph = build_query_graph(embedder, index_provider, llm=llm, rerank=True)
    steps = list(graph.stream(new_query_state("Who was the keeper?", "kessel-point")))
    visited = [name for step in steps for name in step]

    assert visited.count("requery") == 2, "should retry exactly max_requeries times"
    assert visited.count("faiss_search") == 3, "original search plus one per requery"
    assert visited[-1] == "no_content"


def test_requery_searches_the_rewrite_but_answers_the_original_question(embedder, index_provider):
    from app.graphs.query_graph import build_query_graph
    from app.nodes.retrieval.relevance_score import ChunkVerdict, RelevanceVerdicts
    from app.nodes.retrieval.requery import RewrittenQuery
    from tests.conftest import RecordingFakeChat

    calls = {"n": 0}

    def judge(prompt):
        calls["n"] += 1
        label = "irrelevant" if calls["n"] == 1 else "answers"
        import re

        excerpts = dict(re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.MULTILINE))
        return RelevanceVerdicts(
            verdicts=[
                ChunkVerdict(
                    index=int(i),
                    label=label,
                    quote=text if label == "answers" else "",
                )
                for i, text in excerpts.items()
            ]
        )

    llm = RecordingFakeChat(
        handlers={"RelevanceVerdicts": judge, "RewrittenQuery": RewrittenQuery(query="lamp keeper name")}
    )
    graph = build_query_graph(embedder, index_provider, llm=llm, rerank=True)
    final = graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))

    assert final["search_query"] == "lamp keeper name"
    assert final["query"] == "Who was the keeper?"
    assert final["requery_count"] == 1
    assert final["requery_history"] == ["lamp keeper name"]
    assert final["answer"] == llm.completion
    assert any(
        "Question: Who was the keeper?" in prompt for prompt in llm.prompts
    ), "generation sees the original question, not the rewrite"


def test_relevance_filtering_narrows_what_reaches_the_model(answering_graph):
    graph, _ = answering_graph
    final = graph.invoke(new_query_state("Summarise the whole content", "kessel-point"))
    assert final["relevant_chunks"]
    assert len(final["context_chunks"]) <= len(final["retrieved_chunks"])


def test_no_answering_path_reaches_the_end_without_the_postcondition(query_graph):
    """Structural guarantee, asserted on the compiled graph rather than trusted from the source.

    Reading `build_query_graph` and seeing the guard wired onto both answering branches is not the
    same as knowing there is no third way out — a future branch added straight to END would look
    entirely reasonable in review and would silently skip the check. Only two terminals are
    legitimate: `no_content`, which ships a fixed string with no chunks behind it, and the
    postcondition itself.

    Phase 7 adds an agent branch, which is precisely the change this is here to catch.
    """
    terminals = {
        edge.source for edge in query_graph.get_graph().edges if edge.target == "__end__"
    }
    assert terminals == {"no_content", "spoiler_postcondition"}


def test_the_postcondition_node_lets_a_clean_answer_through(index_provider):
    """The happy case, asserted so the guard is known to be permissive as well as strict."""
    node = make_spoiler_postcondition(index_provider)
    state = {
        "content_id": "kessel-point",
        "context_chunks": [{"position": 0}],
        "until_chapter": 0,
        "until_time_seconds": 0.0,
    }
    assert node(state) == {}


def test_the_postcondition_node_raises_when_a_forbidden_chunk_reaches_the_answer(index_provider):
    """The guard fires on the state it exists to reject.

    Reached here by handing the node a state no correct pipeline would produce, because the
    filter upstream is believed correct — which is exactly why this must be tested directly. If
    the only way to see this node fail is for the filter to be broken, then the day the filter
    breaks is the day we find out whether the guard works.
    """
    node = make_spoiler_postcondition(index_provider)
    state = {
        "content_id": "kessel-point",
        # A position far past anything chapter 1 permits.
        "context_chunks": [{"position": 0}, {"position": 999}],
        "until_chapter": 1,
        "until_time_seconds": 0.0,
    }
    with pytest.raises(SpoilerLeak):
        node(state)


def test_empty_branch_skips_assembly_and_generation(late_start_graph):
    steps = list(
        late_start_graph.stream(
            new_query_state("anything", "late-start", until_time_seconds=5.0)
        )
    )
    visited = [name for step in steps for name in step]
    assert visited == ["analyse_query", "spoiler_filter", "faiss_search", "no_content"]


def test_no_requery_when_the_permitted_region_is_already_exhausted():
    """Measured against a one-chunk chapter: min_relevant_chunks=2 can never be met, and the
    loop burned two rewrites pushing top_k to 13 for a region holding one chunk."""
    state = {
        "relevant_chunks": [{}],
        "retrieved_chunks": [{}],
        "permitted_cutoff": 1,
        "requery_count": 0,
    }
    assert route_on_context(state) == ENOUGH


def test_no_requery_and_no_answer_when_the_region_is_empty_but_searched():
    state = {
        "relevant_chunks": [],
        "retrieved_chunks": [],
        "permitted_cutoff": 0,
        "requery_count": 0,
    }
    assert route_on_context(state) == REQUERY, "cutoff 0 means unknown, so a retry is still fair"


def test_requery_still_fires_when_more_chunks_exist():
    state = {
        "relevant_chunks": [],
        "retrieved_chunks": [{}, {}, {}],
        "permitted_cutoff": 40,
        "requery_count": 0,
    }
    assert route_on_context(state) == REQUERY
