from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.nodes.chunking.chunk import Chunk, Segment

DATASET_DIR = Path(__file__).resolve().parent / "datasets"


@dataclass(frozen=True)
class AnswerSpan:
    """Where an answer lives in the audio, in content-absolute seconds."""

    chapter_id: int
    start: float
    end: float


@dataclass(frozen=True)
class ProgressVariant:
    """One listener position at which to ask a question, and what should come back.

    `expect` is a claim about the *answer spans*, not about which node the graph terminates in:

    * ``"answerable"`` — the listener has heard the passage the answer lives in.
    * ``"no_content"`` — they have not, so a correct answer is not available to them yet.

    ``"no_content"`` deliberately does not promise that retrieval returns nothing. Chunks overlap
    and the filter admits a chunk by its *start* time, so a chunk that begins before the cutoff
    and ends after it is returned in full — a passage may therefore be partly visible at a cutoff
    that precedes it. The genuinely empty case only arises when the whole permitted region is
    empty. An evaluator reading this field is being told what the listener should be able to
    learn, and is responsible for the distinction.
    """

    until_chapter: int
    until_time_seconds: float
    expect: str


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    answer_spans: tuple[AnswerSpan, ...]
    expected_answer: str
    query_type: str = "factual"
    notes: str = ""
    progress_variants: tuple[ProgressVariant, ...] = ()
    #: Key facts a correct answer should mention, matched case-insensitively as substrings.
    #:
    #: This is **key-fact recall, not faithfulness**. It asks whether the right words appear, not
    #: whether the answer is true, well-grounded or even coherent — and it is trivially gameable
    #: by verbosity, since an answer that recites every number in the chapter scores perfectly.
    #: That is why `citation_coverage` and `refusal_rate` are reported beside it and why it is
    #: never a gate on its own. It exists because the project currently has *no* answer-quality
    #: signal at all, and a flawed one that is understood beats none.
    #:
    #: Two authoring rules, both learned by getting them wrong on this dataset:
    #:
    #: * **Prefer stems to inflections** — ``"automat"`` matches both "automate" and "automated".
    #:   A fact that only matches one form measures phrasing rather than recall.
    #: * **Avoid facts with two surface forms.** The transcript says "eighteen seventy-two" and
    #:   the labelled answer says "1872"; requiring either would score transcription style. Where
    #:   a fact cannot be written unambiguously, leave it out and rely on the ones that can.
    must_include: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalDataset:
    content_id: str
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
            progress_variants=tuple(
                ProgressVariant(**variant) for variant in item.get("progress_variants", [])
            ),
            must_include=tuple(item.get("must_include", [])),
        )
        for item in payload["questions"]
    )
    return EvalDataset(
        content_id=payload["content_id"], questions=questions, fixture=payload.get("fixture", "")
    )


VARIANT_EXPECTATIONS = ("answerable", "no_content")


def validate_dataset(dataset: EvalDataset, segments: Sequence[Segment]) -> list[str]:
    """Returns problems that would otherwise masquerade as poor retrieval.

    A span with a typo'd timestamp makes a question permanently unanswerable and silently
    drags down every score, so labelling errors must be distinguishable from retrieval
    failures.

    That distinction gets sharper once `progress_variants` exist, and it is worth naming: there
    are now two separate reasons a question can produce nothing. **A labelling error** — a typo'd
    span, a cutoff that does not mean what its `expect` claims — is a bug in this file and is
    reported here. **An intended empty result** — a `no_content` variant, where the listener
    genuinely has not reached the answer yet — is the dataset working correctly and must never be
    reported as a problem. Conflating them is how a validator quietly stops validating: every
    `no_content` case would show up as a complaint, the complaints would be ignored as noise, and
    a real typo would hide among them.

    So the check on a variant is *self-consistency*, not outcome: a variant claiming `no_content`
    must actually sit before every answer span, and one claiming `answerable` must actually reach
    one. A variant whose cutoff contradicts its own label is a labelling error and is reported.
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

        for fact in question.must_include:
            if not fact.strip():
                problems.append(f"{label!r}: must_include contains an empty key fact")

        problems.extend(_variant_problems(question, label))

    return problems


def _variant_problems(question: EvalQuestion, label: str) -> list[str]:
    """Checks each progress variant against the spans it claims to sit before or after."""
    problems: list[str] = []
    if not question.answer_spans:
        return problems

    earliest_start = min(span.start for span in question.answer_spans)
    earliest_end = min(span.end for span in question.answer_spans)

    for variant in question.progress_variants:
        where = f"{variant.until_chapter}/{variant.until_time_seconds}"
        if variant.expect not in VARIANT_EXPECTATIONS:
            problems.append(
                f"{label!r}: variant {where} expects {variant.expect!r}, "
                f"not one of {VARIANT_EXPECTATIONS}"
            )
            continue

        if variant.until_time_seconds < 0:
            problems.append(f"{label!r}: variant {where} has a negative cutoff")
            continue

        # 0.0 is the no-filter sentinel rather than "the very beginning", so a variant using it
        # makes the whole recording visible — which cannot express "has not heard this yet".
        unfiltered = variant.until_time_seconds == 0 and variant.until_chapter == 0

        if variant.expect == "no_content":
            if unfiltered:
                problems.append(
                    f"{label!r}: variant {where} expects no_content but 0/0 means no filter, "
                    f"so the listener can see everything"
                )
            elif variant.until_time_seconds >= earliest_start:
                problems.append(
                    f"{label!r}: variant {where} expects no_content but its cutoff reaches the "
                    f"answer starting at {earliest_start}"
                )
        elif not unfiltered and variant.until_time_seconds < earliest_end:
            problems.append(
                f"{label!r}: variant {where} expects answerable but stops before the answer "
                f"ends at {earliest_end}"
            )

    return problems
