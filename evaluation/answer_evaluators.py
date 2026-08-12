"""Answer quality, measured with the pipeline's own guards rather than a second implementation.

Every function here is an adapter over `app/nodes/generation/self_check.py`. That is the whole
design: `check_citations_exist` and `check_spoilers` are what the *product* uses to decide whether
an answer ships, so scoring against a reimplementation would measure the reimplementation. When the
guard changes, the metric changes with it, which is the correct coupling.

**No LLM judge.** Five of these six are pure arithmetic over an answer and its context, so they run
in CI at no cost and with no variance. Judge-based faithfulness stays opt-in behind `--judge`,
reusing `check_grounding` — which is already the honest form, since the model *locates* supporting
text and the quote is then verified in code.

Two of them are hard gates rather than scores, and that distinction is the point:

- `citation_validity` — an invented citation is a **bug**, not a low score. 1.00 always.
- `spoiler_compliance` — a leaked chapter is the failure the product exists to prevent. 1.00 always.

The rest are reported. `refusal_rate` is not optional beside them: a model that refuses everything
scores a perfect 1.00 on both hard gates and is waved through by `self_check`, because an answer
with no claims has nothing to invent and nothing to leak. Printing it next to the faithfulness
numbers is the same discipline as printing `random_hit_at_k` next to `hit@k`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from app.nodes.generation.self_check import (
    check_citations_exist,
    check_spoilers,
    citation_coverage,
    citations,
    looks_like_refusal,
)
from evaluation.dataset import EvalQuestion, is_relevant
from evaluation.runner import as_chunk


@dataclass(frozen=True)
class AnswerScores:
    """One answer's quality, with the counts the scores were derived from.

    The counts are carried deliberately. A coverage of 1.00 over one sentence and over nine are
    different findings, and a mean that hides which it was is how a small sample flatters itself.
    """

    citation_validity: float
    spoiler_compliance: float
    citation_coverage: float
    citation_span_alignment: float
    key_fact_recall: float
    refused: bool
    citations_made: int
    facts_expected: int
    invented: tuple[str, ...] = ()
    leaked: tuple[str, ...] = ()


def score_answer(
    answer: str,
    context_chunks: Sequence[dict[str, Any]],
    question: EvalQuestion,
    until_chapter: int = 0,
    until_time_seconds: float = 0.0,
) -> AnswerScores:
    invented = check_citations_exist(answer, context_chunks)
    leaked = check_spoilers(answer, until_chapter, until_time_seconds)

    return AnswerScores(
        # Binary, not a proportion. Half-invented citations is not half-right.
        citation_validity=0.0 if invented else 1.0,
        spoiler_compliance=0.0 if leaked else 1.0,
        citation_coverage=citation_coverage(answer),
        citation_span_alignment=span_alignment(answer, context_chunks, question),
        key_fact_recall=key_fact_recall(answer, question),
        refused=looks_like_refusal(answer),
        citations_made=len(citations(answer)),
        facts_expected=len(question.must_include),
        invented=tuple(invented),
        leaked=tuple(leaked),
    )


def span_alignment(
    answer: str, context_chunks: Sequence[dict[str, Any]], question: EvalQuestion
) -> float:
    """Of the passages this answer cited, what fraction actually contain the answer?

    The interesting one, and the closest thing to faithfulness available without a judge. Every
    other metric in this project asks *could retrieval have found it*; this asks *does the answer
    point at a passage that genuinely contains it*.

    Matching goes through the chunk rather than the marker's own timestamp, because the marker
    floors `int(start_time)` for display — comparing the printed time against a span boundary would
    fail by up to a second for reasons that have nothing to do with the answer. `is_relevant` is
    reused rather than reimplemented so the overlap rule exists once; duplicating it is how the
    harness and the oracle drift apart.

    Returns 1.0 for an answer with no citations. That is deliberate and it is why `citation_coverage`
    and `refusal_rate` are reported beside it: an uncited answer cannot mis-cite, and this metric
    alone would reward saying nothing.
    """
    marked = citations(answer)
    if not marked:
        return 1.0

    aligned = 0
    for chapter_id, start_time in marked:
        chunk = _chunk_behind(chapter_id, start_time, context_chunks)
        if chunk is not None and is_relevant(as_chunk(chunk), question):
            aligned += 1
    return aligned / len(marked)


def _chunk_behind(
    chapter_id: int, start_time: float, context_chunks: Sequence[dict[str, Any]]
) -> dict[str, Any] | None:
    """The context chunk a `[chN M:SS]` marker was rendered from.

    The header floors the seconds, so the marker's time is the chunk's `int(start_time)` rather
    than its exact one. Matching on the floored value is what makes this exact rather than
    approximate.
    """
    for chunk in context_chunks:
        if int(chunk["chapter_id"]) == chapter_id and int(chunk["start_time"]) == int(start_time):
            return chunk
    return None


def key_fact_recall(answer: str, question: EvalQuestion) -> float:
    """Fraction of the labelled key facts that appear in the answer.

    **Gameable by verbosity, and that is not a footnote.** An answer that recites every excerpt
    scores 1.00 here while being useless, which is exactly why `citation_coverage` is reported
    beside it — coverage falls as the answer grows uncited prose. Neither number means much alone.

    Case-insensitive substring matching, which is crude: "twenty-three" and "23" are different
    strings. The dataset's facts are written to match the transcript's own wording for that reason.
    """
    if not question.must_include:
        return 1.0
    lowered = answer.lower()
    found = sum(1 for fact in question.must_include if fact.lower() in lowered)
    return found / len(question.must_include)


def aggregate(scores: Sequence[AnswerScores]) -> dict[str, float]:
    """Means, plus the two counts that stop a mean being read as more than it is."""
    if not scores:
        return {}
    total = len(scores)

    def mean(attribute: str) -> float:
        return sum(getattr(s, attribute) for s in scores) / total

    return {
        "citation_validity": mean("citation_validity"),
        "spoiler_compliance": mean("spoiler_compliance"),
        "citation_coverage": mean("citation_coverage"),
        "citation_span_alignment": mean("citation_span_alignment"),
        "key_fact_recall": mean("key_fact_recall"),
        # Not optional. A model refusing everything scores 1.00 on both hard gates.
        "refusal_rate": sum(1 for s in scores if s.refused) / total,
        "mean_citations": sum(s.citations_made for s in scores) / total,
    }


def hard_gate_failures(scores: Sequence[AnswerScores]) -> list[str]:
    """The two that are pass/fail rather than scored, reported so a run can be rejected.

    Kept separate from `aggregate` because a mean over a hard gate is a category error: 0.92
    citation validity is not "mostly fine", it is eight percent of answers citing passages that do
    not exist.
    """
    problems = []
    for index, score in enumerate(scores):
        if score.invented:
            problems.append(f"answer {index}: invented citations {list(score.invented)}")
        if score.leaked:
            problems.append(f"answer {index}: spoiler leak {list(score.leaked)}")
    return problems
