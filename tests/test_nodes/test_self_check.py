import pytest

from app.graphs.states import new_query_state
from app.nodes.generation.self_check import (
    ClaimCheck,
    GroundingReport,
    check_citations_exist,
    check_grounding,
    check_spoilers,
    citation_coverage,
    citations,
    describe,
    looks_like_refusal,
    make_self_check,
)
from app.services.llm_service import UnavailableChatModel
from tests.conftest import RecordingFakeChat


def chunk(chapter, start, text):
    return {
        "text": text,
        "chapter_id": chapter,
        "start_time": start,
        "end_time": start + 6.0,
        "token_count": len(text.split()),
        "chunk_index": 0,
        "score": 0.5,
        "position": 0,
    }


def grounding(*pairs):
    report = GroundingReport(
        claims=[ClaimCheck(claim=claim, support=support) for claim, support in pairs]
    )
    return RecordingFakeChat(handlers={"GroundingReport": report})


CONTEXT = "[ch1 0:12] The keeper's name was Elias Thorn, and he had served the light for thirty-one years."


def state_for(answer, **kw):
    state = new_query_state("how long did he serve?", "b", **kw)
    state["answer"] = answer
    state["generated"] = True
    state["assembled_context"] = CONTEXT
    state["context_chunks"] = [chunk(1, 12.1, CONTEXT.split("] ")[1])]
    return state


def test_cited_context_keeps_only_the_excerpts_the_answer_cites():
    """The audit is one of two model calls a question costs, and it was re-reading every excerpt
    to place claims that each already name their source."""
    from app.nodes.generation.self_check import cited_context

    chunks = [
        chunk(1, 12.1, "Elias Thorn served the light for thirty-one years."),
        chunk(2, 90.0, "The lamp was replaced in the spring of that year."),
        chunk(3, 200.0, "Fog rolled in from the eastern shoals every autumn."),
    ]
    full = "\n\n".join(f"[ch{c['chapter_id']} {int(c['start_time']) // 60}:"
                       f"{int(c['start_time']) % 60:02d}] {c['text']}" for c in chunks)

    scoped = cited_context("He served thirty-one years. [ch1 0:12]", chunks, full)

    assert "Elias Thorn" in scoped
    assert "lamp was replaced" not in scoped
    assert "Fog rolled in" not in scoped
    assert len(scoped) < len(full)


def test_cited_context_falls_back_when_the_answer_cites_nothing():
    """Nothing to narrow to. The coverage check fails such an answer on its own account."""
    from app.nodes.generation.self_check import cited_context

    chunks = [chunk(1, 12.1, "Elias Thorn served the light for thirty-one years.")]
    full = "[ch1 0:12] Elias Thorn served the light for thirty-one years."
    assert cited_context("He served a long time.", chunks, full) == full


def test_cited_context_falls_back_when_no_marker_matches_a_shown_chunk():
    """An invented citation must not shrink the audit to nothing — check_citations_exist reports
    the invention separately, and the grounding check still needs something to work against."""
    from app.nodes.generation.self_check import cited_context

    chunks = [chunk(1, 12.1, "Elias Thorn served the light for thirty-one years.")]
    full = "[ch1 0:12] Elias Thorn served the light for thirty-one years."
    assert cited_context("Something else. [ch9 9:99]", chunks, full) == full


def test_citations_are_parsed_to_chapter_and_seconds():
    assert citations("stuff [ch2 1:32] more [ch3 12:05]") == [(2, 92), (3, 725)]
    assert citations("no markers here") == []


def test_invented_citation_is_detected():
    """Fully deterministic, and it catches what a model will not self-report: a plausible
    marker invented to satisfy the instruction to cite."""
    chunks = [chunk(1, 12.1, "text")]
    assert check_citations_exist("claim [ch1 0:12]", chunks) == []
    assert check_citations_exist("claim [ch9 9:99]", chunks) == ["[ch9 9:99]"]


def test_citation_to_a_chunk_never_shown_is_invented():
    chunks = [chunk(1, 12.1, "text")]
    assert check_citations_exist("claim [ch2 1:32]", chunks) == ["[ch2 1:32]"]


def test_spoiler_breach_by_chapter():
    assert check_spoilers("claim [ch3 3:48]", until_chapter=1, until_time_seconds=0) == [
        "cited chapter 3 beyond chapter 1"
    ]


def test_spoiler_breach_by_time():
    breaches = check_spoilers("claim [ch1 5:00]", until_chapter=0, until_time_seconds=100.0)
    assert breaches and "beyond 100s" in breaches[0]


def test_no_spoiler_breach_within_progress():
    assert check_spoilers("claim [ch1 0:12]", until_chapter=2, until_time_seconds=300.0) == []


def test_no_progress_filter_means_no_breach_possible():
    assert check_spoilers("claim [ch9 9:00]", until_chapter=0, until_time_seconds=0.0) == []


def test_citation_coverage_measures_sentences_not_presence():
    """The spec's '>= 1 citation' is satisfied by a two-claim answer with one citation, leaving
    most of it unattributed."""
    assert citation_coverage("One [ch1 0:12]. Two.") == pytest.approx(0.5)
    assert citation_coverage("One [ch1 0:12]. Two [ch1 0:20].") == pytest.approx(1.0)
    assert citation_coverage("No citations at all.") == 0.0
    assert citation_coverage("") == 0.0


def test_refusal_is_recognised():
    assert looks_like_refusal("There is no mention of the Marianne in these excerpts.")
    assert not looks_like_refusal("He served for thirty-one years. [ch1 0:12]")


def test_grounding_accepts_a_verifiable_quote():
    llm = grounding(("He served thirty-one years", "he had served the light for thirty-one years"))
    unsupported, examined = check_grounding(llm, "He served thirty-one years. [ch1 0:12]", CONTEXT)
    assert unsupported == []
    assert examined == 1


def test_grounding_rejects_a_fabricated_quote():
    """The 4b lesson applied: the model locates evidence, the code rules on it."""
    llm = grounding(("He retired in May", "he retired in May after thirty-four years"))
    unsupported, examined = check_grounding(llm, "He retired in May.", CONTEXT)
    assert unsupported == ["He retired in May"]
    assert examined == 1


def test_grounding_rejects_a_claim_with_no_quote():
    llm = grounding(("He had a cat", ""))
    unsupported, _ = check_grounding(llm, "He had a cat.", CONTEXT)
    assert unsupported == ["He had a cat"]


def test_grounding_is_silent_when_the_model_is_absent():
    """Fail open: an unavailable auditor must not condemn every answer."""
    unsupported, examined = check_grounding(UnavailableChatModel(), "anything", CONTEXT)
    assert unsupported == []
    assert examined == 0


def test_passing_answer_is_accepted():
    llm = grounding(("He served thirty-one years", "he had served the light for thirty-one years"))
    results = make_self_check(llm, enabled=True)(
        state_for("He served thirty-one years. [ch1 0:12]")
    )["self_check_results"]

    assert results["passed"]
    assert results["grounded"]
    assert results["citations_valid"]
    assert results["no_spoilers"]
    assert results["citation_coverage"] == 1.0


def test_invented_citation_fails_the_check():
    llm = grounding(("He served thirty-one years", "he had served the light for thirty-one years"))
    results = make_self_check(llm, enabled=True)(
        state_for("He served thirty-one years. [ch7 7:77]")
    )["self_check_results"]

    assert not results["passed"]
    assert results["invented_citations"] == ["[ch7 7:77]"]


def test_thin_citation_coverage_fails_the_check():
    llm = grounding(
        ("He served thirty-one years", "he had served the light for thirty-one years"),
        ("He never missed a night", "he had served the light for thirty-one years"),
    )
    answer = "He served thirty-one years [ch1 0:12]. He never missed a night. He kept a cat. He wrote a ledger."
    results = make_self_check(llm, enabled=True)(state_for(answer))["self_check_results"]

    assert results["citation_coverage"] < 0.5
    assert not results["passed"]


def test_refusal_is_accepted_without_citations():
    """A refusal makes no claims, so demanding citations from it would force fabrication."""
    llm = grounding()
    results = make_self_check(llm, enabled=True)(
        state_for("There is no mention of that in these excerpts.")
    )["self_check_results"]

    assert results["refusal"]
    assert results["passed"]


def test_disabled_self_check_is_skipped():
    llm = grounding(("x", "y"))
    results = make_self_check(llm, enabled=False)(state_for("anything"))["self_check_results"]
    assert results == {"skipped": True}
    assert llm.schemas == []


def test_fallback_answers_are_not_audited():
    """The fallback is a fixed notice plus raw excerpts, not a model claim. Auditing it would
    fail on coverage and trigger retries that cannot succeed."""
    llm = grounding(("x", "y"))
    state = state_for("notice text with no citations")
    state["generated"] = False
    results = make_self_check(llm, enabled=True)(state)["self_check_results"]
    assert results == {"skipped": True}
    assert llm.schemas == []


def test_feedback_names_what_to_fix():
    results = {
        "unsupported_claims": ["He retired in May"],
        "invented_citations": ["[ch9 9:00]"],
        "spoiler_breaches": [],
        "citation_coverage": 0.5,
        "refusal": False,
    }
    feedback = describe(results)
    assert "He retired in May" in feedback
    assert "[ch9 9:00]" in feedback
    assert "citation to every sentence" in feedback
