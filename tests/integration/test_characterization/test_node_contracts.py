"""Every node, callable on its own, with the exact keys it returns.

Two halves on purpose.

`FACTORIES` is the only place in this package that names an import path, so a future move edits
one table. A failure here after a move means "update the path", which is expected churn — not a
behaviour regression.

The second half reads the eleven closures back off the compiled graph via
`builder.nodes[name].runnable`. It names no module and needs no editing however far the files
move, and it is what actually pins "the graph is wired to callables that return these keys".
Verified against the current tree: all eleven invoke cleanly against a 4-dimensional in-memory
index and a stub encoder — no network, no model download, no file written.
"""

import pytest

from app.state.query_state import new_query_state
from app.models.llm import NullLLM
from tests.integration.test_characterization.conftest import STUB_CHUNKS

# ------------------------------------------------------------------------------ the import half

FACTORIES = {
    "analyse_query": ("app.nodes.retrieval.query_analysis", "make_query_analysis"),
    "spoiler_filter": ("app.nodes.retrieval.spoiler_filter", "make_spoiler_filter"),
    "faiss_search": ("app.nodes.retrieval.faiss_search", "make_faiss_search"),
    "score_relevance": ("app.nodes.retrieval.relevance_score", "make_relevance_score"),
    "requery": ("app.nodes.retrieval.requery", "make_requery"),
    "context_assembly": ("app.nodes.generation.context_assembly", "make_context_assembly"),
    "generate": ("app.nodes.generation.generate", "make_generate"),
    "self_check": ("app.nodes.generation.self_check", "make_self_check"),
}

# The three that used to live inline in the graph file, before the restructure extracted them.
# They are plain functions, not factories, which is why they get their own table rather than
# joining FACTORIES above.
TERMINAL_NODES = {
    "bump_retry": ("app.nodes.generation.terminal", "bump_retry"),
    "disclaim": ("app.nodes.generation.terminal", "disclaim"),
    "no_content": ("app.nodes.generation.terminal", "no_content"),
}


@pytest.mark.parametrize("node", sorted(FACTORIES))
def test_every_factory_is_importable_and_is_itself_callable(node):
    """Only the import path and "is this a callable factory function" — not that calling it
    produces a callable closure. That's a distinct claim, and it is what
    `test_every_registered_node_is_callable_and_returns_these_keys` below actually verifies, by
    reading the closures back off the compiled graph rather than calling each factory again here.
    """
    import importlib

    module_path, attribute = FACTORIES[node]
    factory = getattr(importlib.import_module(module_path), attribute)
    assert callable(factory)


@pytest.mark.parametrize("node", sorted(TERMINAL_NODES))
def test_every_terminal_node_is_importable_and_callable(node):
    import importlib

    module_path, attribute = TERMINAL_NODES[node]
    assert callable(getattr(importlib.import_module(module_path), attribute))


def test_the_three_tri_state_flags_default_to_settings():
    """`settings.X if enabled is None else enabled`, three times, pinned as behaviour.

    Passing `enabled=None` must read config; passing a bool must override it. A refactor that
    replaced the sentinel with `enabled: bool = False` would silently disable three nodes on
    every production call, and nothing else here would notice — the graph shape is unchanged
    because these nodes are unconditional.
    """
    from app.settings import get_settings
    from app.nodes.generation.self_check import make_self_check
    from app.nodes.retrieval.query_analysis import make_query_analysis
    from app.nodes.retrieval.relevance_score import make_relevance_score

    settings = get_settings()
    assert settings.enable_llm_query_analysis is True
    assert settings.enable_reranking is True
    assert settings.enable_self_check is True

    # enabled=None reads settings: the LLM path runs and NullLLM's None triggers the fallback,
    # which is observable as the warning.
    analysis = make_query_analysis(NullLLM(), enabled=None)({"query": "Who was the keeper?"})
    assert analysis["errors"] == ["llm query analysis unavailable; used rule-based classifier"]

    # enabled=False overrides settings: no model is consulted, so no warning.
    assert "errors" not in make_query_analysis(NullLLM(), enabled=False)(
        {"query": "Who was the keeper?"}
    )

    chunks = [{"text": "a", "score": 0.9}, {"text": "b", "score": 0.5}]
    assert make_relevance_score(NullLLM(), enabled=False)(
        {"query": "q", "retrieved_chunks": chunks}
    ) == {"relevant_chunks": chunks, "dropped_chunks": 0}
    assert make_self_check(NullLLM(), enabled=False)(
        {"answer": "x", "generated": True}
    ) == {"self_check_results": {"skipped": True}}


# ----------------------------------------------------------------------------- the wiring half

# A state rich enough that every node has something to do. Hand-built rather than captured from
# a run, so a node reading a key nobody set fails loudly here rather than in production.
def hand_built_state():
    chunks = [
        {
            "text": chunk.text,
            "chapter_id": chunk.chapter_id,
            "start_time": chunk.start_time,
            "end_time": chunk.end_time,
            "token_count": chunk.token_count,
            "chunk_index": chunk.chunk_index,
            "score": 1.0 - 0.2 * chunk.chunk_index,
            "position": chunk.chunk_index,
        }
        for chunk in STUB_CHUNKS
    ]
    return {
        **new_query_state("Who was the keeper?", "stub-book"),
        "query_type": "factual",
        "query_scope": "narrow",
        "top_k": 3,
        "permitted_cutoff": 4,
        "total_chunks": 4,
        "retrieved_chunks": chunks,
        "relevant_chunks": chunks,
        "assembled_context": "[ch1 0:00] the lighthouse stood on black rock",
        "context_chunks": chunks[:1],
        "answer": "The lighthouse stood on black rock. [ch1 0:00]",
        "generated": True,
    }


# The exact key set each node returns for `hand_built_state()`. Verified against HEAD.
NODE_OUTPUT_KEYS = {
    "analyse_query": {"errors", "query_scope", "query_type", "top_k"},
    "spoiler_filter": {"permitted_cutoff", "total_chunks"},
    "faiss_search": {"retrieved_chunks"},
    "score_relevance": {"errors", "relevant_chunks"},
    "requery": {"errors", "requery_count", "requery_history", "search_query", "top_k"},
    "context_assembly": {"assembled_context", "audio_references", "context_chunks"},
    "generate": {"answer", "errors", "generated"},
    "self_check": {"check_feedback", "self_check_results"},
    "bump_retry": {"retry_count"},
    "disclaim": {"answer", "errors"},
    "no_content": {"answer", "audio_references"},
}


@pytest.mark.parametrize("node", sorted(NODE_OUTPUT_KEYS))
def test_every_registered_node_is_callable_and_returns_these_keys(node, stub_graph):
    """Reads the closure off the compiled graph, so no import path is named.

    `StateNodeSpec.runnable` is a RunnableCallable, not a bare function — `callable()` on it is
    False, which is why this goes through `.invoke` rather than calling it directly.
    """
    runnable = stub_graph.builder.nodes[node].runnable
    update = runnable.invoke(hand_built_state())

    assert isinstance(update, dict), f"{node} must return a partial state dict"
    assert set(update) == NODE_OUTPUT_KEYS[node]
    assert set(update) <= set(
        __import__("typing").get_type_hints(
            __import__("app.state.query_state", fromlist=["QueryState"]).QueryState
        )
    ), f"{node} writes a key QueryState does not declare"


def test_no_node_returns_the_state_it_was_given(stub_graph):
    """Nodes return only what they changed; LangGraph merges. A node that returned the whole
    state would defeat the `operator.add` reducers by re-submitting the accumulated list."""
    for node in NODE_OUTPUT_KEYS:
        state = hand_built_state()
        update = stub_graph.builder.nodes[node].runnable.invoke(state)
        assert update is not state
        assert set(update) != set(state)


# ------------------------------------------------- the three inline nodes, byte for byte
#
# Their bodies moved to app.nodes.generation.terminal. These pin the exact output.


def test_bump_retry_increments_from_absent_and_from_present():
    from app.nodes.generation.terminal import bump_retry

    assert bump_retry({}) == {"retry_count": 1}
    assert bump_retry({"retry_count": 0}) == {"retry_count": 1}
    assert bump_retry({"retry_count": 1}) == {"retry_count": 2}


def test_disclaim_appends_the_disclaimer_after_a_blank_line():
    from app.nodes.generation.terminal import DISCLAIMER, disclaim

    assert disclaim({"answer": "The keeper served thirty-one years."}) == {
        "answer": f"The keeper served thirty-one years.\n\n{DISCLAIMER}",
        "errors": ["answer failed self-check after retries; returned with a disclaimer"],
    }


def test_disclaim_on_a_missing_answer_still_produces_the_two_newlines():
    """Pinned because it is ugly and therefore a tempting thing to "fix" during extraction.

    `state.get('answer', '')` means an absent answer yields a string that opens with two blank
    lines. That is what ships today. Changing it is allowed; changing it silently is not.
    """
    from app.nodes.generation.terminal import DISCLAIMER, disclaim

    assert disclaim({})["answer"] == f"\n\n{DISCLAIMER}"


def test_no_content_returns_the_fixed_message_and_clears_references():
    from app.nodes.generation.terminal import NO_CONTENT_MESSAGE, no_content

    assert no_content({}) == {"answer": NO_CONTENT_MESSAGE, "audio_references": []}
    # Ignores everything in state — the message is fixed, not generated.
    assert no_content(hand_built_state()) == {
        "answer": NO_CONTENT_MESSAGE,
        "audio_references": [],
    }


def test_the_three_user_visible_strings_verbatim():
    """Product copy, not prompts. Pinned here because two of them live in
    app.nodes.generation.terminal next to the nodes that use them and must travel with them."""
    from app.nodes.generation.terminal import DISCLAIMER, NO_CONTENT_MESSAGE
    from app.nodes.generation.generate import UNAVAILABLE_NOTICE

    assert NO_CONTENT_MESSAGE == (
        "Nothing in the part of this book you have listened to so far covers that. "
        "The answer may appear later on."
    )
    assert DISCLAIMER == (
        "Note: this answer could not be fully verified against the recording. "
        "Treat the details as uncertain and check the cited passages."
    )
    assert UNAVAILABLE_NOTICE == (
        "The language model is unavailable, so no answer was generated. "
        "The most relevant excerpts are listed below."
    )


# ------------------------------------------------------- describe(), the one generated prompt
#
# Not extracted to .md (see the ruling), but its output becomes `check_feedback` and is
# interpolated into the generation prompt. It is the only path where model-derived text re-enters
# a prompt, so its exact wording is pinned before anything near it moves.

CLEAN = {
    "unsupported_claims": [],
    "invented_citations": [],
    "spoiler_breaches": [],
    "refusal": False,
    "citation_coverage": 1.0,
}


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, ""),
        (
            {"refusal": True, "citation_coverage": 0.0},
            "",
        ),
        (
            {"unsupported_claims": ["He served forty years."]},
            "These claims are not supported by the excerpts, remove them: He served forty years.",
        ),
        (
            {"unsupported_claims": ["a", "b", "c", "d"]},
            "These claims are not supported by the excerpts, remove them: a; b; c",
        ),
        (
            {"invented_citations": ["[ch9 9:99]"]},
            "These citations do not exist: [ch9 9:99]. "
            "Only cite markers shown in the excerpts.",
        ),
        (
            {"spoiler_breaches": ["cited chapter 3 beyond chapter 1", "ignored"]},
            "Do not reference content the listener has not reached: "
            "cited chapter 3 beyond chapter 1",
        ),
        (
            {"citation_coverage": 0.5},
            "Add a citation to every sentence that makes a claim.",
        ),
    ],
)
def test_describe_wording_per_failure(overrides, expected):
    """Note the two silent truncations pinned above: unsupported claims are cut to three and
    joined with '; ', and only the *first* spoiler breach is reported."""
    from app.nodes.generation.self_check import describe

    assert describe({**CLEAN, **overrides}) == expected


def test_describe_joins_all_four_notes_with_single_spaces():
    from app.nodes.generation.self_check import describe

    assert describe(
        {
            "unsupported_claims": ["c1", "c2", "c3", "c4"],
            "invented_citations": ["[ch9 9:99]", "[ch8 8:88]"],
            "spoiler_breaches": ["cited chapter 3 beyond chapter 1", "second"],
            "refusal": False,
            "citation_coverage": 0.5,
        }
    ) == (
        "These claims are not supported by the excerpts, remove them: c1; c2; c3 "
        "These citations do not exist: [ch9 9:99], [ch8 8:88]. "
        "Only cite markers shown in the excerpts. "
        "Do not reference content the listener has not reached: "
        "cited chapter 3 beyond chapter 1 "
        "Add a citation to every sentence that makes a claim."
    )
