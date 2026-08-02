from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from app.nodes.chunking.chunk import Chunk, Segment

DATASET_DIR = Path(__file__).resolve().parent / "datasets"


@dataclass(frozen=True)
class AnswerSpan:
    """Where an answer lives in the audio, in book-absolute seconds."""

    chapter_id: int
    start: float
    end: float


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    answer_spans: tuple[AnswerSpan, ...]
    expected_answer: str
    query_type: str = "factual"
    notes: str = ""


@dataclass(frozen=True)
class EvalDataset:
    book_id: str
    questions: tuple[EvalQuestion, ...]
    fixture: str = ""


def is_relevant(chunk: Chunk, question: EvalQuestion) -> bool:
    """A chunk is relevant if it overlaps any answer span in the same chapter.

    Ground truth is anchored to time, not to chunk ids, because chunk ids change whenever
    chunk size or overlap changes — which is precisely what the harness exists to sweep.
    Timestamps come from the source audio and survive every re-chunking.
    """
    return any(
        span.chapter_id == chunk.chapter_id
        and chunk.start_time < span.end
        and chunk.end_time > span.start
        for span in question.answer_spans
    )


def count_relevant(chunks: Sequence[Chunk], question: EvalQuestion) -> int:
    return sum(is_relevant(chunk, question) for chunk in chunks)


def load_dataset(path: str | Path) -> EvalDataset:
    payload = json.loads(Path(path).read_text())
    questions = tuple(
        EvalQuestion(
            question=item["question"],
            answer_spans=tuple(AnswerSpan(**span) for span in item["answer_spans"]),
            expected_answer=item.get("expected_answer", ""),
            query_type=item.get("query_type", "factual"),
            notes=item.get("notes", ""),
        )
        for item in payload["questions"]
    )
    return EvalDataset(
        book_id=payload["book_id"], questions=questions, fixture=payload.get("fixture", "")
    )


def validate_dataset(dataset: EvalDataset, segments: Sequence[Segment]) -> list[str]:
    """Returns problems that would otherwise masquerade as poor retrieval.

    A span with a typo'd timestamp makes a question permanently unanswerable and silently
    drags down every score, so labelling errors must be distinguishable from retrieval
    failures.
    """
    problems: list[str] = []
    if not dataset.questions:
        problems.append("dataset contains no questions")

    bounds: dict[int, tuple[float, float]] = {}
    for segment in segments:
        low, high = bounds.get(segment.chapter_id, (segment.start, segment.end))
        bounds[segment.chapter_id] = (min(low, segment.start), max(high, segment.end))

    for question in dataset.questions:
        label = question.question[:48]
        if not question.answer_spans:
            problems.append(f"{label!r}: no answer spans")
        for span in question.answer_spans:
            if span.end <= span.start:
                problems.append(f"{label!r}: span {span.start}-{span.end} is empty or reversed")
            if span.chapter_id not in bounds:
                problems.append(f"{label!r}: chapter {span.chapter_id} is not in the transcript")
                continue
            low, high = bounds[span.chapter_id]
            if span.start < low or span.end > high:
                problems.append(
                    f"{label!r}: span {span.start}-{span.end} falls outside chapter "
                    f"{span.chapter_id} ({low}-{high})"
                )
    return problems
