import pytest

from app.graphs.states import new_query_state
from app.nodes.generation.context_assembly import (
    assemble,
    audio_reference,
    deduplicate,
    header,
    make_context_assembly,
    order_chronologically,
    timestamp,
)
from app.nodes.generation.generate import (
    SYSTEM_PROMPT,
    UNAVAILABLE_NOTICE,
    build_prompt,
    make_generate,
)
from app.services.llm_service import UnavailableChatModel


def chunk(chapter, start, text, end=None):
    return {
        "text": text,
        "chapter_id": chapter,
        "start_time": start,
        "end_time": end if end is not None else start + 5.0,
        "token_count": len(text.split()),
        "chunk_index": 0,
        "score": 0.5,
        "position": 0,
    }


def words(text):
    return len(text.split())


def test_timestamp_formatting():
    assert timestamp(0) == "0:00"
    assert timestamp(72.9) == "1:12"
    assert timestamp(3600) == "60:00"


def test_header_is_compact():
    """A verbose header costs ~12 tokens per chunk; at 15 chunks that is ~180 tokens of
    context spent on formatting."""
    assert header(chunk(2, 92.9, "x")) == "[ch2 1:32]"
    assert len(header(chunk(2, 92.9, "x"))) < len("[Chapter 2, 01:32-01:39]")


def test_ordering_is_chronological_not_by_score():
    scrambled = [chunk(3, 200.0, "c"), chunk(1, 10.0, "a"), chunk(2, 100.0, "b")]
    assert [c["text"] for c in order_chronologically(scrambled)] == ["a", "b", "c"]


def test_ordering_breaks_ties_within_a_chapter_by_time():
    same_chapter = [chunk(1, 30.0, "later"), chunk(1, 10.0, "earlier")]
    assert [c["text"] for c in order_chronologically(same_chapter)] == ["earlier", "later"]


def test_deduplicate_drops_text_contained_in_a_neighbour():
    chunks = [chunk(1, 0.0, "the keeper watched the storm roll in"), chunk(1, 2.0, "the keeper watched")]
    assert [c["text"] for c in deduplicate(chunks)] == ["the keeper watched the storm roll in"]


def test_deduplicate_prefers_the_longer_version_regardless_of_order():
    chunks = [chunk(1, 0.0, "the keeper watched"), chunk(1, 2.0, "the keeper watched the storm")]
    assert [c["text"] for c in deduplicate(chunks)] == ["the keeper watched the storm"]


def test_deduplicate_keeps_genuinely_distinct_chunks():
    chunks = [chunk(1, 0.0, "the keeper watched"), chunk(1, 9.0, "gulls circled the harbour")]
    assert len(deduplicate(chunks)) == 2


def test_assemble_includes_headers_and_blank_line_separators():
    context, included = assemble([chunk(1, 12.1, "Elias Thorn kept the light")], 1000, words)
    assert context == "[ch1 0:12] Elias Thorn kept the light"
    assert len(included) == 1


def test_assemble_stops_before_exceeding_the_budget():
    chunks = [chunk(1, float(i * 10), f"chunk number {i} " + "filler " * 10) for i in range(6)]
    context, included = assemble(chunks, 40, words)
    assert 0 < len(included) < 6
    assert words(context) <= 40 + words(header(chunks[0]))


def test_assemble_always_includes_at_least_one_chunk():
    """A single oversized chunk is better than an empty context: the alternative is refusing
    to answer a question the corpus can answer."""
    huge = chunk(1, 0.0, "word " * 500)
    context, included = assemble([huge], 10, words)
    assert len(included) == 1
    assert context


def test_assemble_on_nothing_returns_nothing():
    context, included = assemble([], 100, words)
    assert context == ""
    assert included == []


def test_audio_reference_carries_playback_position():
    reference = audio_reference(chunk(2, 92.9, "x", end=99.3))
    assert reference == {
        "chapter_id": 2,
        "start_time": 92.9,
        "end_time": 99.3,
        "label": "[ch2 1:32]",
    }


def test_context_assembly_node_populates_state():
    node = make_context_assembly(words)
    state = new_query_state("q", "b")
    state["retrieved_chunks"] = [chunk(2, 100.0, "second"), chunk(1, 10.0, "first")]
    update = node(state)

    assert update["assembled_context"].index("first") < update["assembled_context"].index("second")
    assert len(update["context_chunks"]) == 2
    assert [r["chapter_id"] for r in update["audio_references"]] == [1, 2]


def test_prompt_contains_context_question_and_style():
    state = new_query_state("Who kept the light?", "b")
    state["assembled_context"] = "[ch1 0:12] Elias Thorn kept the light"
    state["query_type"] = "factual"
    prompt = build_prompt(state)

    assert "Elias Thorn kept the light" in prompt
    assert "Who kept the light?" in prompt
    assert "one or two sentences" in prompt


def test_prompt_style_varies_by_query_type():
    state = new_query_state("q", "b")
    state["assembled_context"] = "ctx"
    state["query_type"] = "summary"
    assert "chronological" in build_prompt(state)
    state["query_type"] = "specific"
    assert "verbatim" in build_prompt(state)


def test_system_prompt_forbids_outside_knowledge_and_requires_citations():
    assert "only" in SYSTEM_PROMPT.lower()
    assert "cite" in SYSTEM_PROMPT.lower()


def test_generate_returns_the_model_answer(scripted_llm):
    node = make_generate(scripted_llm)
    state = new_query_state("Who kept the light?", "b")
    state["assembled_context"] = "[ch1 0:12] Elias Thorn kept the light"
    update = node(state)

    assert update["answer"] == scripted_llm.completion
    assert "errors" not in update
    assert scripted_llm.systems[0] == SYSTEM_PROMPT


def test_generate_falls_back_to_excerpts_when_the_model_is_absent():
    node = make_generate(UnavailableChatModel())
    state = new_query_state("q", "b")
    state["assembled_context"] = "[ch1 0:12] Elias Thorn kept the light"
    state["context_chunks"] = [chunk(1, 12.1, "Elias Thorn kept the light")]
    update = node(state)

    assert UNAVAILABLE_NOTICE in update["answer"]
    assert "Elias Thorn kept the light" in update["answer"]
    assert update["errors"]


def test_generate_without_context_reports_an_error_not_an_invented_answer(scripted_llm):
    node = make_generate(scripted_llm)
    update = node(new_query_state("q", "b"))
    assert UNAVAILABLE_NOTICE in update["answer"]
    assert update["errors"]
    assert scripted_llm.prompts == [], "the model must not be called without context"


def test_retry_prompt_carries_feedback_and_suppresses_commentary():
    """Without the suppression clause the model narrates the correction into the answer the
    user reads ("Note: I did not include...")."""
    state = new_query_state("q", "b")
    state["assembled_context"] = "ctx"
    state["retry_count"] = 1
    state["check_feedback"] = "These claims are not supported: he retired in May"
    prompt = build_prompt(state)

    assert "not supported" in prompt
    assert "no commentary" in prompt


def test_first_attempt_carries_no_feedback():
    state = new_query_state("q", "b")
    state["assembled_context"] = "ctx"
    state["check_feedback"] = "stale feedback"
    assert "stale feedback" not in build_prompt(state)


def test_generated_flag_distinguishes_real_answers_from_fallbacks(scripted_llm):
    state = new_query_state("q", "b")
    state["assembled_context"] = "[ch1 0:12] text"
    assert make_generate(scripted_llm)(state)["generated"] is True
    assert make_generate(UnavailableChatModel())(state)["generated"] is False
