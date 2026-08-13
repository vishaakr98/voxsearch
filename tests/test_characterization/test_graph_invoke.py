"""What `graph.invoke` returns today, on fixed inputs.

Written against the stub book from conftest rather than the Kessel fixture wherever the
assertion is about *shape*, so a run costs milliseconds and no model. The Kessel fixture is used
only where the assertion is about real retrieval, and there it reuses the session-scoped
`embedder`/`index_provider` the existing 383 tests already pay for.

The two traversals that matter most are at the bottom: `bump_retry` and `disclaim`. Nothing in
the existing suite reaches either — `test_streaming_yields_one_update_per_node` stops at
self_check and `test_requery_loop_runs_and_terminates` ends at no_content — and they are two of
the three nodes lifted out of query_graph.py into app.nodes.generation.terminal.
"""

import pytest

from app.graphs.query_graph import build_query_graph
from app.nodes.generation.terminal import DISCLAIMER, NO_CONTENT_MESSAGE
from app.state.query_state import new_query_state
from app.nodes.generation.generate import UNAVAILABLE_NOTICE

# Every key present in the final state of the degraded (NullLLM) path, and nothing else.
# Absent by design: `search_query` (no requery ran), `check_feedback` and `dropped_chunks` (both
# only written on paths this input does not take), `session_id`, `user_email`.
DEGRADED_KEYS = {
    "answer", "assembled_context", "audio_references", "book_id", "context_chunks", "errors",
    "generated", "permitted_cutoff", "query", "query_scope", "query_type", "relevant_chunks",
    "requery_count", "requery_history", "retrieved_chunks", "retry_count", "self_check_results",
    "top_k", "total_chunks", "until_chapter", "until_time_seconds",
}

# The three keys the answering path adds on top.
ANSWERING_EXTRA_KEYS = {"check_feedback", "dropped_chunks"}

CHUNK_KEYS = {
    "chapter_id", "chunk_index", "end_time", "position", "score", "start_time", "text",
    "token_count",
}


@pytest.fixture(scope="module")
def degraded(stub_graph):
    return stub_graph.invoke(new_query_state("Who was the keeper?", "stub-book"))


def test_the_final_state_carries_exactly_these_keys(degraded):
    assert set(degraded) == DEGRADED_KEYS


def test_the_inputs_survive_untouched(degraded):
    """`query` is never overwritten — requery writes `search_query` instead — and the progress
    inputs are read-only. Pinned because a node returning `{"query": ...}` would silently answer
    a different question."""
    assert degraded["query"] == "Who was the keeper?"
    assert degraded["book_id"] == "stub-book"
    assert degraded["until_chapter"] == 0
    assert degraded["until_time_seconds"] == 0.0


def test_analysis_classifies_and_sizes_retrieval(degraded):
    assert degraded["query_type"] == "factual"
    assert degraded["query_scope"] == "narrow"
    assert degraded["top_k"] == 3


def test_the_spoiler_filter_permits_the_whole_stub_book(degraded):
    assert degraded["permitted_cutoff"] == 4
    assert degraded["total_chunks"] == 4
    assert degraded["permitted_cutoff"] == degraded["total_chunks"]


def test_retrieval_returns_top_k_flat_dicts_ranked_by_score(degraded):
    hits = degraded["retrieved_chunks"]
    assert len(hits) == 3
    assert all(set(hit) == CHUNK_KEYS for hit in hits)
    assert [hit["chunk_index"] for hit in hits] == [0, 1, 2]
    # Tolerance stated: the stub vectors are exactly representable as float64 but the index is
    # float32, so 0.8 arrives as 0.800000011920929. 1e-6 is four orders of magnitude below the
    # 0.2 gap between adjacent hits, so ordering can never be in doubt.
    assert [hit["score"] for hit in hits] == pytest.approx([1.0, 0.8, 0.6], abs=1e-6)
    assert [hit["score"] for hit in hits] == sorted(
        (hit["score"] for hit in hits), reverse=True
    )


def test_reranking_fails_open_and_keeps_every_chunk(degraded):
    """NullLLM.structured returns None, `score_batch` returns None, and relevance_score keeps
    everything unscored rather than dropping it. Note it returns no `dropped_chunks` on this
    path — the fail-open branch omits the key entirely."""
    assert len(degraded["relevant_chunks"]) == 3
    assert "dropped_chunks" not in degraded
    assert all("relevance" not in chunk for chunk in degraded["relevant_chunks"])


def test_context_assembly_produces_this_exact_block(degraded):
    """The whole point of pinning a prompt: this string *is* the experiment.

    The `[chN M:SS]` markers come from `context_assembly.header`, and the citation format
    documented in generate.SYSTEM_PROMPT and parsed by self_check.CITATION has to agree with
    them. Asserted three ways below.
    """
    assert degraded["assembled_context"] == (
        "[ch1 0:00] the lighthouse stood on black rock\n"
        "\n"
        "[ch1 1:12] the keeper trimmed the wick\n"
        "\n"
        "[ch2 1:32] the ship struck the outer shoal"
    )


def test_the_citation_marker_format_is_shared_by_prompt_header_and_parser(degraded):
    """The three-way coupling, pinned in one place.

    generate.SYSTEM_PROMPT:11 hardcodes `[ch2 1:32]` as its example. context_assembly.header
    emits that format. self_check.CITATION parses it. Extracting the prompt to a .md file
    separates the example from the code that has to keep agreeing with it, so the agreement gets
    an assertion.
    """
    from app.nodes.generation.context_assembly import header
    from app.nodes.generation.generate import SYSTEM_PROMPT
    from app.nodes.generation.self_check import CITATION

    marker = header(degraded["context_chunks"][2])
    assert marker == "[ch2 1:32]"
    assert marker in SYSTEM_PROMPT
    assert CITATION.fullmatch(marker) is not None


def test_context_chunks_and_audio_references_describe_the_same_passages(degraded):
    assert len(degraded["context_chunks"]) == 3
    assert degraded["audio_references"] == [
        {"chapter_id": 1, "start_time": 0.0, "end_time": 12.0, "label": "[ch1 0:00]"},
        {"chapter_id": 1, "start_time": 72.0, "end_time": 84.0, "label": "[ch1 1:12]"},
        {"chapter_id": 2, "start_time": 92.0, "end_time": 104.0, "label": "[ch2 1:32]"},
    ]


def test_the_degraded_answer_is_the_notice_plus_the_excerpts(degraded):
    assert degraded["answer"] == (
        f"{UNAVAILABLE_NOTICE}\n"
        "\n"
        "[ch1 0:00] the lighthouse stood on black rock\n"
        "\n"
        "[ch1 1:12] the keeper trimmed the wick\n"
        "\n"
        "[ch2 1:32] the ship struck the outer shoal"
    )
    assert degraded["generated"] is False


def test_a_fallback_answer_is_not_audited(degraded):
    """`generated is False` short-circuits self_check, because auditing a fixed notice would fail
    on citation coverage and trigger retries the missing model cannot satisfy."""
    assert degraded["self_check_results"] == {"skipped": True}
    assert "check_feedback" not in degraded


def test_the_three_fail_open_warnings_accumulate_in_node_order(degraded):
    """Exact strings and exact order. The order *is* the reducer working: `errors` is
    Annotated[..., operator.add], so this list is the append sequence of three different nodes
    down one path. A reducer that silently degraded to last-write-wins leaves one entry."""
    assert degraded["errors"] == [
        "llm query analysis unavailable; used rule-based classifier",
        "relevance scoring unavailable; kept all chunks unscored",
        "generation unavailable; returned excerpts instead",
    ]


def test_no_loop_ran(degraded):
    assert degraded["requery_count"] == 0
    assert degraded["retry_count"] == 0
    assert degraded["requery_history"] == []


def test_the_traversal_of_the_happy_path_is_exactly_this(stub_graph):
    steps = list(stub_graph.stream(new_query_state("Who was the keeper?", "stub-book")))
    assert [name for step in steps for name in step] == [
        "analyse_query",
        "spoiler_filter",
        "faiss_search",
        "score_relevance",
        "context_assembly",
        "generate",
        "self_check",
    ]


def test_the_spoiler_filter_narrows_retrieval_through_the_graph(stub_graph):
    final = stub_graph.invoke(
        new_query_state("Who was the keeper?", "stub-book", until_chapter=1)
    )
    assert final["permitted_cutoff"] == 2
    assert len(final["retrieved_chunks"]) == 2
    assert {hit["chapter_id"] for hit in final["retrieved_chunks"]} == {1}


# ------------------------------------------------------------- the answering path, once
#
# One test with a real LLM stand-in, reusing the `scripted_llm` fixture the suite already has
# (tests/conftest.py:157) rather than rebuilding an identical ScriptedLLM by hand — that fixture
# is function-scoped and needs no embedder, so there is no cost reason to avoid it here. Its
# purpose is the key set: three keys only appear when a model answers.


def test_the_answering_path_adds_exactly_two_keys(stub_embedder, stub_provider, scripted_llm):
    graph = build_query_graph(stub_embedder, stub_provider, llm=scripted_llm)
    final = graph.invoke(new_query_state("Who was the keeper?", "stub-book"))

    assert set(final) == DEGRADED_KEYS | ANSWERING_EXTRA_KEYS
    assert final["answer"] == scripted_llm.completion
    assert final["generated"] is True
    assert final["errors"] == []
    assert final["dropped_chunks"] == 0
    # No handler is scripted for GroundingReport, so check_grounding sees None and examines
    # nothing — which is the fail-open path, not a pass.
    assert scripted_llm.schemas == ["QueryClassification", "RelevanceVerdicts", "GroundingReport"]
    assert final["self_check_results"] == {
        "grounded": True,
        "claims_examined": 0,
        "unsupported_claims": [],
        "citations_valid": True,
        "invented_citations": [],
        "citation_coverage": 1.0,
        "cited": True,
        "no_spoilers": True,
        "spoiler_breaches": [],
        "refusal": False,
        "passed": True,
    }
    assert final["check_feedback"] == ""


# ---------------------------------------------------- the two branches nothing else reaches


class AlwaysCitesChapterThree:
    """Stands in for a broken retrieval filter: cites ch3 4:30 whatever it was shown.

    Adapted from the sibling branch's spoiler-leak file. Not a realistic model — the point is
    that it is the only way to make `self_check` fail, and therefore the only way to observe
    `bump_retry` and `disclaim` running at all.
    """

    def __init__(self):
        self.completions = 0

    def available(self):
        return True

    def complete(self, prompt, system=""):
        self.completions += 1
        return "The keeper's post was discontinued. [ch3 4:30]"

    def structured(self, prompt, schema, system=""):
        return None


def test_a_failed_self_check_regenerates_twice_then_disclaims(stub_embedder, stub_provider):
    """The full regenerate loop and the disclaim terminal, as a traversal.

    This is the test that fails if `bump_retry` is dropped from the branch during extraction:
    without it the loop has no counter, `route_on_answer` returns REGENERATE forever and
    LangGraph raises on recursion_limit rather than shipping a disclaimed answer.
    """
    fake = AlwaysCitesChapterThree()
    graph = build_query_graph(stub_embedder, stub_provider, llm=fake)
    steps = list(
        graph.stream(new_query_state("Who was the keeper?", "stub-book", until_chapter=1))
    )

    assert [name for step in steps for name in step] == [
        "analyse_query",
        "spoiler_filter",
        "faiss_search",
        "score_relevance",
        "context_assembly",
        "generate",
        "self_check",
        "bump_retry",
        "generate",
        "self_check",
        "bump_retry",
        "generate",
        "self_check",
        "disclaim",
    ]
    assert fake.completions == 3, "one generation per attempt: initial plus max_answer_retries"


def test_the_disclaimed_answer_and_its_state(stub_embedder, stub_provider):
    fake = AlwaysCitesChapterThree()
    graph = build_query_graph(stub_embedder, stub_provider, llm=fake)
    final = graph.invoke(
        new_query_state("Who was the keeper?", "stub-book", until_chapter=1)
    )

    assert final["retry_count"] == 2
    assert final["answer"] == (
        "The keeper's post was discontinued. [ch3 4:30]\n\n" + DISCLAIMER
    )
    assert final["errors"][-1] == (
        "answer failed self-check after retries; returned with a disclaimer"
    )
    assert final["self_check_results"]["spoiler_breaches"] == [
        "cited chapter 3 beyond chapter 1"
    ]
    assert final["self_check_results"]["invented_citations"] == ["[ch3 4:30]"]
    assert final["self_check_results"]["no_spoilers"] is False
    assert final["self_check_results"]["passed"] is False
    # The guards are independent: the model fabricated, retrieval did not leak.
    assert {hit["chapter_id"] for hit in final["retrieved_chunks"]} == {1}
    assert {chunk["chapter_id"] for chunk in final["context_chunks"]} == {1}


def test_the_empty_region_terminal_reaches_no_content(late_start_graph):
    """Reuses `late_start_graph` (tests/conftest.py:189) rather than hand-building a second
    late-start book: its first chunk starts at 10s, so `until_time_seconds=5.0` excludes
    everything, and `test_both_reducers_accumulate_through_the_real_graph` in this same package
    already forces the real session embedder to load, so a bespoke stub buys nothing here.
    """
    steps = list(
        late_start_graph.stream(
            new_query_state("anything", "late-start", until_time_seconds=5.0)
        )
    )
    assert [name for step in steps for name in step] == [
        "analyse_query",
        "spoiler_filter",
        "faiss_search",
        "no_content",
    ]

    final = late_start_graph.invoke(
        new_query_state("anything", "late-start", until_time_seconds=5.0)
    )
    assert final["permitted_cutoff"] == 0
    assert final["retrieved_chunks"] == []
    assert final["answer"] == NO_CONTENT_MESSAGE
    assert final["audio_references"] == []
    assert "listener progress excludes the entire book" in final["errors"]
