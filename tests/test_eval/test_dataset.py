import pytest

from app.nodes.chunking.chunk import Chunk
from evaluation.dataset import (
    DATASET_DIR,
    AnswerSpan,
    EvalDataset,
    EvalQuestion,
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
