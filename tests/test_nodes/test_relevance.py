import pytest

from app.graphs.states import new_query_state
from app.nodes.retrieval.relevance_score import (
    LABEL_SCORES,
    ChunkVerdict,
    RelevanceVerdicts,
    build_prompt,
    make_relevance_score,
)
from app.services.llm_service import UnavailableChatModel
from tests.conftest import RecordingFakeChat, label_every_excerpt


def chunk(text, score=0.5, chapter=1, start=0.0):
    return {
        "text": text,
        "chapter_id": chapter,
        "start_time": start,
        "end_time": start + 5.0,
        "token_count": len(text.split()),
        "chunk_index": 0,
        "score": score,
        "position": 0,
    }


def state_with(*chunks):
    state = new_query_state("how long did the keeper serve?", "b")
    state["retrieved_chunks"] = list(chunks)
    return state


def verdicts(*labels, quotes=None):
    """Emits verdicts that pass quote verification unless `quotes` overrides them."""

    def handler(prompt):
        import re

        excerpts = dict(re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.MULTILINE))
        built = []
        for i, label in enumerate(labels, start=1):
            if quotes is not None:
                quote = quotes[i - 1]
            else:
                quote = excerpts.get(str(i), "") if label == "answers" else ""
            built.append(ChunkVerdict(index=i, label=label, quote=quote))
        return RelevanceVerdicts(verdicts=built)

    return handler


def test_label_scores_match_the_spec_rubric():
    assert LABEL_SCORES == {"answers": 0.9, "context": 0.6, "tangential": 0.2, "irrelevant": 0.0}


def test_prompt_numbers_excerpts_from_the_batch_offset():
    prompt = build_prompt("q", [chunk("first"), chunk("second")], offset=4)
    assert "5. first" in prompt
    assert "6. second" in prompt
    assert "Question: q" in prompt


def test_weak_chunks_are_dropped_and_strong_ones_kept():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers", "irrelevant", "context")})
    node = make_relevance_score(llm, enabled=True)
    update = node(state_with(chunk("a"), chunk("b"), chunk("c")))

    assert [c["text"] for c in update["relevant_chunks"]] == ["a", "c"]
    assert update["dropped_chunks"] == 1


def test_tangential_falls_below_the_threshold():
    """0.2 is the spec's score for 'mentions the same people but does not answer' — exactly the
    on-topic non-answer that cosine similarity cannot detect."""
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("tangential")})
    update = make_relevance_score(llm, enabled=True)(state_with(chunk("a")))
    assert update["relevant_chunks"] == []
    assert update["dropped_chunks"] == 1


def test_chunks_are_reordered_by_relevance_not_similarity():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("context", "answers")})
    node = make_relevance_score(llm, enabled=True)
    update = node(state_with(chunk("high similarity", score=0.9), chunk("real answer", score=0.3)))
    assert [c["text"] for c in update["relevant_chunks"]] == ["real answer", "high similarity"]


def test_similarity_breaks_ties_within_a_relevance_label():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers", "answers")})
    node = make_relevance_score(llm, enabled=True)
    update = node(state_with(chunk("weaker", score=0.4), chunk("stronger", score=0.8)))
    assert [c["text"] for c in update["relevant_chunks"]] == ["stronger", "weaker"]


def test_relevance_is_recorded_on_each_kept_chunk():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers")})
    update = make_relevance_score(llm, enabled=True)(state_with(chunk("a")))
    assert update["relevant_chunks"][0]["relevance"] == 0.9


def test_fails_open_when_the_model_is_unavailable():
    """Losing the answer is worse than keeping noise, so an absent model keeps everything."""
    node = make_relevance_score(UnavailableChatModel(), enabled=True)
    update = node(state_with(chunk("a"), chunk("b")))
    assert len(update["relevant_chunks"]) == 2
    assert update["errors"]


def test_fails_open_when_the_verdict_count_does_not_match():
    """A short verdict list means the model lost track of the excerpts, so every score in the
    batch is suspect — applying it partially would silently drop good chunks."""
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers")})
    node = make_relevance_score(llm, enabled=True)
    update = node(state_with(chunk("a"), chunk("b"), chunk("c")))
    assert len(update["relevant_chunks"]) == 3
    assert update["errors"]


def test_out_of_range_indices_are_ignored_and_trigger_fail_open():
    def handler(prompt):
        return RelevanceVerdicts(verdicts=[ChunkVerdict(index=99, label="answers")])

    node = make_relevance_score(RecordingFakeChat(handlers={"RelevanceVerdicts": handler}), enabled=True)
    update = node(state_with(chunk("a")))
    assert len(update["relevant_chunks"]) == 1
    assert update["errors"]


def test_large_result_sets_are_scored_in_batches():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": label_every_excerpt("answers")})
    node = make_relevance_score(llm, enabled=True)
    update = node(state_with(*[chunk(f"c{i}") for i in range(15)]))

    assert len(update["relevant_chunks"]) == 15
    assert len(llm.schemas) == 2, "15 chunks at batch size 12 should take two calls"


def test_unquoted_answer_claim_is_demoted():
    """The measured failure: an 8B model calls almost everything a direct answer. Requiring a
    verbatim quote makes the claim falsifiable."""
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers", quotes=[""])})
    update = make_relevance_score(llm, enabled=True)(state_with(chunk("the villagers rarely spoke to him")))
    assert update["relevant_chunks"] == []


def test_fabricated_quote_is_demoted():
    llm = RecordingFakeChat(
        handlers={
            "RelevanceVerdicts": verdicts("answers", quotes=["he served for thirty-one years"])
        }
    )
    update = make_relevance_score(llm, enabled=True)(state_with(chunk("the villagers rarely spoke to him")))
    assert update["relevant_chunks"] == []


def test_genuine_quote_survives_verification():
    text = "The keeper's name was Elias Thorn, and he had served the light for thirty-one years."
    llm = RecordingFakeChat(
        handlers={
            "RelevanceVerdicts": verdicts("answers", quotes=["he had served the light for thirty-one years"])
        }
    )
    update = make_relevance_score(llm, enabled=True)(state_with(chunk(text)))
    assert update["relevant_chunks"][0]["relevance"] == 0.9


def test_verification_tolerates_whitespace_and_case_differences():
    text = "He had served the light for thirty-one years."
    llm = RecordingFakeChat(
        handlers={"RelevanceVerdicts": verdicts("answers", quotes=["  HE HAD  served the LIGHT  "])}
    )
    update = make_relevance_score(llm, enabled=True)(state_with(chunk(text)))
    assert update["relevant_chunks"][0]["relevance"] == 0.9


def test_trivially_short_quote_is_not_evidence():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers", quotes=["the"])})
    update = make_relevance_score(llm, enabled=True)(state_with(chunk("the villagers rarely spoke")))
    assert update["relevant_chunks"] == []


def test_no_chunks_means_no_call():
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("answers")})
    update = make_relevance_score(llm, enabled=True)(new_query_state("q", "b"))
    assert update["relevant_chunks"] == []
    assert llm.schemas == []


def test_disabled_reranking_passes_chunks_through_without_calling_the_model():
    """Default configuration. Ablation measured re-ranking as harmful, so the node must be a
    no-op that still leaves the graph shape intact for the requery router."""
    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("irrelevant")})
    update = make_relevance_score(llm, enabled=False)(state_with(chunk("a"), chunk("b")))
    assert len(update["relevant_chunks"]) == 2
    assert update["dropped_chunks"] == 0
    assert llm.schemas == []


def test_disabled_reranking_preserves_similarity_order():
    llm = RecordingFakeChat()
    update = make_relevance_score(llm, enabled=False)(
        state_with(chunk("first", score=0.9), chunk("second", score=0.4))
    )
    assert [c["text"] for c in update["relevant_chunks"]] == ["first", "second"]


def test_default_comes_from_config():
    from app.config import get_settings

    llm = RecordingFakeChat(handlers={"RelevanceVerdicts": verdicts("irrelevant")})
    update = make_relevance_score(llm)(state_with(chunk("a")))
    if get_settings().enable_reranking:
        assert update["relevant_chunks"] == []
    else:
        assert len(update["relevant_chunks"]) == 1
        assert llm.schemas == []
