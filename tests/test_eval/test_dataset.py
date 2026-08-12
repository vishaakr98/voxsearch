import pytest

from app.nodes.chunking.chunk import Chunk
from evaluation.dataset import (
    DATASET_DIR,
    AnswerSpan,
    EvalDataset,
    EvalQuestion,
    ProgressVariant,
    count_relevant,
    is_relevant,
    load_dataset,
    validate_dataset,
)


def question(*spans: AnswerSpan) -> EvalQuestion:
    return EvalQuestion(question="q", answer_spans=spans, expected_answer="a")


def chunk(chapter: int, start: float, end: float) -> Chunk:
    return Chunk("text", chapter, start, end, 10, 0)


def test_overlapping_chunk_is_relevant():
    q = question(AnswerSpan(1, 12.0, 19.0))
    assert is_relevant(chunk(1, 10.0, 15.0), q)
    assert is_relevant(chunk(1, 15.0, 25.0), q)
    assert is_relevant(chunk(1, 0.0, 60.0), q)


def test_non_overlapping_chunk_is_not_relevant():
    q = question(AnswerSpan(1, 12.0, 19.0))
    assert not is_relevant(chunk(1, 0.0, 12.0), q)
    assert not is_relevant(chunk(1, 19.0, 30.0), q)


def test_same_times_in_a_different_chapter_are_not_relevant():
    """Chapter is part of the key, so per-file timestamp collisions cannot create phantom hits."""
    q = question(AnswerSpan(1, 12.0, 19.0))
    assert not is_relevant(chunk(2, 12.0, 19.0), q)


def test_relevance_survives_rechunking():
    """The point of anchoring ground truth to time: the same span matches whatever the chunk
    boundaries happen to be."""
    q = question(AnswerSpan(1, 12.0, 19.0))
    coarse = [chunk(1, 0.0, 40.0)]
    fine = [chunk(1, 0.0, 10.0), chunk(1, 10.0, 20.0), chunk(1, 20.0, 30.0)]
    assert count_relevant(coarse, q) == 1
    assert count_relevant(fine, q) == 1


def test_count_relevant_counts_every_overlapping_chunk():
    q = question(AnswerSpan(1, 5.0, 25.0))
    chunks = [chunk(1, 0.0, 10.0), chunk(1, 10.0, 20.0), chunk(1, 20.0, 30.0), chunk(2, 5.0, 25.0)]
    assert count_relevant(chunks, q) == 3


def test_validation_accepts_the_shipped_dataset(kessel_segments):
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    assert validate_dataset(dataset, kessel_segments) == []


def test_shipped_dataset_covers_every_chapter_and_query_type(kessel_segments):
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    chapters = {span.chapter_id for q in dataset.questions for span in q.answer_spans}
    types = {q.query_type for q in dataset.questions}
    assert chapters == {1, 2, 3}
    assert {"factual", "analytical", "specific", "summary"} <= types


def test_every_shipped_question_is_answerable(kessel_segments, kessel_chunks):
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    for q in dataset.questions:
        assert count_relevant(kessel_chunks, q) > 0, q.question


def test_validation_flags_a_span_outside_the_transcript(kessel_segments):
    dataset = EvalDataset("b", (question(AnswerSpan(1, 5000.0, 6000.0)),))
    problems = validate_dataset(dataset, kessel_segments)
    assert any("falls outside chapter" in p for p in problems)


def test_validation_flags_an_unknown_chapter(kessel_segments):
    dataset = EvalDataset("b", (question(AnswerSpan(99, 1.0, 2.0)),))
    problems = validate_dataset(dataset, kessel_segments)
    assert any("not in the transcript" in p for p in problems)


def test_validation_flags_a_reversed_span(kessel_segments):
    dataset = EvalDataset("b", (question(AnswerSpan(1, 20.0, 10.0)),))
    problems = validate_dataset(dataset, kessel_segments)
    assert any("empty or reversed" in p for p in problems)


def test_validation_flags_a_question_with_no_spans(kessel_segments):
    dataset = EvalDataset("b", (question(),))
    problems = validate_dataset(dataset, kessel_segments)
    assert any("no answer spans" in p for p in problems)


def test_validation_flags_an_empty_dataset(kessel_segments):
    assert any("no questions" in p for p in validate_dataset(EvalDataset("b", ()), kessel_segments))


# ------------------------------------------------------------ progress variants and key facts


def variant_question(*variants: ProgressVariant) -> EvalQuestion:
    """One question answered at 12.1-18.9, with whatever variants a test wants to check."""
    return EvalQuestion(
        question="q",
        answer_spans=(AnswerSpan(1, 12.1, 18.9),),
        expected_answer="a",
        progress_variants=variants,
    )


def test_the_shipped_dataset_has_two_progress_variants_per_question(kessel_segments):
    """The point of the addition: the spoiler filter goes from unmeasured to measured.

    Every question now carries a position before its answer and one after, which is the smallest
    grid that can tell "the filter hides it" apart from "retrieval could never find it".
    """
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    assert all(len(q.progress_variants) == 2 for q in dataset.questions)
    assert sum(len(q.progress_variants) for q in dataset.questions) == 24
    assert validate_dataset(dataset, kessel_segments) == []


def test_every_shipped_question_names_at_least_one_key_fact():
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    assert all(q.must_include for q in dataset.questions)


def test_the_shipped_key_facts_appear_in_the_expected_answer_or_the_notes():
    """A key fact nobody could extract from the labelled answer is a labelling error.

    `must_include` is scored against a *generated* answer, so nothing forces it to be consistent
    with `expected_answer`. Checking it here keeps the two from drifting into disagreement, which
    would show up later as an unexplainable recall score.
    """
    dataset = load_dataset(DATASET_DIR / "kessel_point.json")
    for question in dataset.questions:
        haystack = f"{question.expected_answer} {question.notes}".lower()
        for fact in question.must_include:
            assert fact.lower() in haystack, (
                f"{question.question!r} requires {fact!r}, which its own expected answer omits"
            )


def test_validation_flags_a_no_content_variant_that_can_see_the_answer(kessel_segments):
    dataset = EvalDataset(
        content_id="b", questions=(variant_question(ProgressVariant(0, 20.0, "no_content")),)
    )
    assert "reaches the answer" in " ".join(validate_dataset(dataset, kessel_segments))


def test_validation_flags_a_no_content_variant_using_the_no_filter_sentinel(kessel_segments):
    """0/0 means "unfiltered", not "the very beginning" — so it cannot express "not yet heard"."""
    dataset = EvalDataset(
        content_id="b", questions=(variant_question(ProgressVariant(0, 0.0, "no_content")),)
    )
    assert "no filter" in " ".join(validate_dataset(dataset, kessel_segments))


def test_validation_flags_an_answerable_variant_that_stops_too_early(kessel_segments):
    dataset = EvalDataset(
        content_id="b", questions=(variant_question(ProgressVariant(0, 5.0, "answerable")),)
    )
    assert "stops before the answer" in " ".join(validate_dataset(dataset, kessel_segments))


def test_validation_flags_an_unknown_expectation(kessel_segments):
    dataset = EvalDataset(
        content_id="b", questions=(variant_question(ProgressVariant(0, 5.0, "maybe")),)
    )
    assert "not one of" in " ".join(validate_dataset(dataset, kessel_segments))


def test_a_correctly_labelled_no_content_variant_is_not_a_problem(kessel_segments):
    """The half that matters most: an intended empty result is the dataset working, not a bug.

    If this ever starts reporting a problem, every `no_content` case becomes noise, the noise
    gets ignored, and a genuine labelling typo hides among it.
    """
    dataset = EvalDataset(
        content_id="b",
        questions=(
            variant_question(
                ProgressVariant(0, 6.0, "no_content"), ProgressVariant(0, 18.9, "answerable")
            ),
        ),
    )
    assert validate_dataset(dataset, kessel_segments) == []


def test_an_empty_key_fact_is_flagged(kessel_segments):
    dataset = EvalDataset(
        content_id="b",
        questions=(
            EvalQuestion(
                question="q",
                answer_spans=(AnswerSpan(1, 12.1, 18.9),),
                expected_answer="a",
                must_include=("  ",),
            ),
        ),
    )
    assert "empty key fact" in " ".join(validate_dataset(dataset, kessel_segments))
