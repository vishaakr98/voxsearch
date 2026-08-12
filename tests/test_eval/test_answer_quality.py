"""The project's first answer-quality measurement, and the ways it could lie.

Most of these are about the metrics' failure modes rather than their happy paths, because an
answer-quality number that cannot be wrong is not measuring anything. The two that matter most:

- a refusal scores a perfect 1.00 on both hard gates, so `refusal_rate` has to be reported beside
  them or "no invented citations, no spoilers" is describing a model that said nothing;
- `citation_span_alignment` returns 1.00 for an uncited answer, so it rewards silence unless
  `citation_coverage` is read next to it.

Neither is a defect. Both are why the evaluators come as a set.
"""

import pytest

from evaluation.answer_evaluators import (
    aggregate,
    hard_gate_failures,
    key_fact_recall,
    score_answer,
    span_alignment,
)
from evaluation.dataset import AnswerSpan, EvalQuestion


def question(**overrides) -> EvalQuestion:
    base = dict(
        question="Who was the keeper?",
        answer_spans=(AnswerSpan(chapter_id=1, start=0.0, end=30.0),),
        expected_answer="Marianne",
        must_include=("Marianne",),
    )
    base.update(overrides)
    return EvalQuestion(**base)


CONTEXT = [
    {"chapter_id": 1, "start_time": 12.0, "end_time": 24.0, "text": "the keeper was Marianne",
     "token_count": 8, "chunk_index": 0, "score": 0.9, "position": 0},
    {"chapter_id": 3, "start_time": 270.0, "end_time": 280.0, "text": "the post was discontinued",
     "token_count": 8, "chunk_index": 9, "score": 0.4, "position": 9},
]


# ------------------------------------------------------------------ the hard gates


def test_a_grounded_answer_passes_both_hard_gates():
    scores = score_answer("The keeper was Marianne. [ch1 0:12]", CONTEXT, question())
    assert scores.citation_validity == 1.0
    assert scores.spoiler_compliance == 1.0
    assert not scores.invented and not scores.leaked


def test_an_invented_citation_fails_outright_rather_than_scoring_low():
    """Half-invented citations is not half-right. The gate is binary because the failure is."""
    scores = score_answer("The keeper was Marianne. [ch9 9:99]", CONTEXT, question())
    assert scores.citation_validity == 0.0
    assert scores.invented == ("[ch9 9:99]",)


def test_a_spoiler_fails_the_compliance_gate():
    scores = score_answer(
        "The post was discontinued. [ch3 4:30]", CONTEXT, question(), until_chapter=1
    )
    assert scores.spoiler_compliance == 0.0
    assert scores.leaked


def test_hard_gate_failures_name_the_answer_and_the_reason():
    """A run has to be rejectable, and 'something failed' is not actionable at 36 variants."""
    good = score_answer("Marianne. [ch1 0:12]", CONTEXT, question())
    bad = score_answer("Marianne. [ch9 9:99]", CONTEXT, question())

    problems = hard_gate_failures([good, bad])
    assert len(problems) == 1
    assert "answer 1" in problems[0] and "[ch9 9:99]" in problems[0]


# ------------------------------------------------------------------ the refusal hole


REFUSAL = "The excerpts do not contain the answer."


def test_a_refusal_scores_perfectly_on_both_hard_gates():
    """**The reason refusal_rate is not optional.**

    This is the exact phrasing `generate.py`'s system prompt instructs the model to use. It invents
    no citations and leaks no chapters, so it is a flawless answer by both gates — and `self_check`
    accepts it without citations too. Reported alone, the two gates would describe a model that had
    stopped answering as a model that had got better.
    """
    scores = score_answer(REFUSAL, CONTEXT, question())

    assert scores.citation_validity == 1.0
    assert scores.spoiler_compliance == 1.0
    assert scores.refused is True


def test_refusal_detection_is_marker_based_and_that_is_a_known_limit():
    """`looks_like_refusal` matches the phrasings the prompt asks for, not refusal in general.

    An off-script "I don't know" is not counted, so `refusal_rate` is a floor rather than a
    measurement. Pinned rather than left to be discovered when the number looks reassuring.
    """
    from app.nodes.generation.self_check import looks_like_refusal

    assert looks_like_refusal(REFUSAL) is True
    assert looks_like_refusal("I don't know.") is False


def test_refusal_rate_surfaces_it_in_the_aggregate():
    scores = [
        score_answer(REFUSAL, CONTEXT, question()),
        score_answer("Marianne. [ch1 0:12]", CONTEXT, question()),
    ]
    numbers = aggregate(scores)

    assert numbers["citation_validity"] == 1.0
    assert numbers["spoiler_compliance"] == 1.0
    assert numbers["refusal_rate"] == 0.5, "the gates look perfect; this is what says otherwise"


# ------------------------------------------------------------------ span alignment


def test_span_alignment_credits_a_citation_that_lands_in_the_answer_span():
    """The closest thing to faithfulness available without a judge: not 'could retrieval find it'
    but 'does the answer point at a passage that contains it'."""
    assert span_alignment("Marianne. [ch1 0:12]", CONTEXT, question()) == 1.0


def test_span_alignment_penalises_a_citation_outside_the_answer_span():
    """The chunk exists and the citation is valid — it simply does not contain the answer. No
    other metric in this project can tell those apart."""
    assert span_alignment("Marianne. [ch3 4:30]", CONTEXT, question()) == 0.0


def test_span_alignment_matches_through_the_chunk_not_the_printed_time():
    """The marker floors int(start_time) for display, so comparing the printed second against a
    span boundary would fail by up to a second for reasons unrelated to the answer."""
    context = [dict(CONTEXT[0], start_time=12.7)]
    assert span_alignment("Marianne. [ch1 0:12]", context, question()) == 1.0


def test_an_uncited_answer_scores_perfectly_which_is_why_coverage_is_reported():
    """Deliberate and dangerous: an answer that cites nothing cannot mis-cite. Alone this metric
    rewards saying nothing, which is what `citation_coverage` beside it is for."""
    scores = score_answer("The keeper was Marianne.", CONTEXT, question())
    assert scores.citation_span_alignment == 1.0
    assert scores.citation_coverage == 0.0


# ------------------------------------------------------------------ key fact recall


def test_key_fact_recall_counts_the_labelled_facts():
    q = question(must_include=("Marianne", "twenty-three"))
    assert key_fact_recall("Marianne served twenty-three years.", q) == 1.0
    assert key_fact_recall("Marianne served.", q) == 0.5
    assert key_fact_recall("Nobody knows.", q) == 0.0


def test_key_fact_recall_is_gameable_by_verbosity():
    """Asserted rather than footnoted. An answer that recites the whole transcript scores 1.00 and
    is useless — which is why coverage is reported next to it and why this is never a gate."""
    q = question(must_include=("Marianne",))
    padded = "Marianne. " + "Also here is everything else in the recording. " * 20

    assert key_fact_recall(padded, q) == 1.0
    scores = score_answer(padded, CONTEXT, q)
    assert scores.citation_coverage < 0.1, "coverage is what notices the padding"


def test_a_question_with_no_labelled_facts_does_not_drag_the_mean_down():
    assert key_fact_recall("anything", question(must_include=())) == 1.0


# ------------------------------------------------------------------ the aggregate carries counts


def test_the_aggregate_reports_citation_counts_beside_the_means():
    """A coverage of 1.00 over one sentence and over nine are different findings."""
    numbers = aggregate([score_answer("Marianne. [ch1 0:12]", CONTEXT, question())])
    assert numbers["mean_citations"] == 1.0


def test_an_empty_run_aggregates_to_nothing_rather_than_dividing_by_zero():
    assert aggregate([]) == {}
