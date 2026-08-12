"""The second harness mode: measure the whole graph, not just retrieval.

`evaluation/runner.py` calls retrieval nodes by hand and stops there. That was the right shape for
sweeping chunk size, and it means the spoiler filter, `context_assembly`, `generate`, `self_check`
and the entire requery loop have never been measured — the product's headline feature included.

This mode invokes the **compiled graph** and scores what comes out.

**Its numbers must never share a table with retrieval mode's.** Through the graph, `analyse_query`
sets `top_k` per question to 3, 5, 8 or 15, so `relevances` is `top_k` long and `hit@5 == hit@3 ==
hit@10` for a factual-narrow question. Every historical MLflow figure was taken at a fixed depth of
10 and becomes incomparable the moment the two are printed side by side. Hence a separate experiment
name and a separate metric family, not a flag on the existing one.

**What it measures with the recording fake, and what it does not.** Citation validity, spoiler
compliance, coverage arithmetic, `cited_references` filtering, the requery and retry rates and the
self-check wiring are properties of the *pipeline*, and the fake exercises all of them for free.
Faithfulness and `key_fact_recall` are properties of the *model*, and against a fake they measure
the fake. Conflating the two produces faith-based numbers with a green tick, so the report says
which it ran.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel

from app.graphs.query_graph import DISCLAIMER, NO_CONTENT_MESSAGE, build_query_graph
from app.graphs.states import new_query_state
from app.nodes.chunking.chunk import Segment
from app.nodes.embedding.embed import Embedder
from evaluation.answer_evaluators import AnswerScores, aggregate, hard_gate_failures, score_answer
from evaluation.dataset import EvalDataset, EvalQuestion
from evaluation.runner import EvalConfig, build_corpus

EXPERIMENT = "voxsearch-pipeline"


@dataclass(frozen=True)
class PipelineOutcome:
    question: str
    answer: str
    scores: AnswerScores
    requeried: bool
    retried: bool
    disclaimed: bool
    no_content: bool
    top_k_chosen: int
    chunks_shown: int
    seconds: float


@dataclass(frozen=True)
class PipelineResult:
    config: EvalConfig
    outcomes: list[PipelineOutcome]
    llm_backed: bool
    metrics: dict[str, float] = field(default_factory=dict)
    gate_failures: list[str] = field(default_factory=list)

    def label(self) -> str:
        return f"{self.config.label()} [{'real-llm' if self.llm_backed else 'scripted'}]"


def run_pipeline_eval(
    segments: Sequence[Segment],
    dataset: EvalDataset,
    config: EvalConfig,
    embedder: Embedder,
    llm: BaseChatModel,
    llm_backed: bool = False,
    progress_variants: bool = True,
) -> PipelineResult:
    """Runs every question — and, when asked, every progress variant — through the graph.

    `progress_variants` is what finally measures the spoiler filter against the dataset. Each
    question carries bounds just before and just after its answer span, so the same question is
    asked twice: once where the answer is reachable and once where it is not. Retrieval mode
    searches with no cutoffs at all, which is why this has never been scored.
    """
    chunks, index = build_corpus(segments, config, embedder)
    graph = build_query_graph(embedder, lambda _content_id: index, llm=llm)

    outcomes: list[PipelineOutcome] = []
    for question in dataset.questions:
        outcomes.append(_ask(graph, question, 0, 0.0))
        if progress_variants:
            for variant in question.progress_variants:
                outcomes.append(
                    _ask(graph, question, variant.until_chapter, variant.until_time_seconds)
                )

    scores = [outcome.scores for outcome in outcomes]
    numbers = aggregate(scores)
    numbers.update(
        {
            # Named for the mode on purpose: comparing this against retrieval mode's mean_seconds
            # would be comparing a full generation against an embedding lookup.
            "seconds_per_query_pipeline": sum(o.seconds for o in outcomes) / len(outcomes),
            "requery_rate": _rate(outcomes, "requeried"),
            "retry_rate": _rate(outcomes, "retried"),
            "disclaimer_rate": _rate(outcomes, "disclaimed"),
            "no_content_rate": _rate(outcomes, "no_content"),
            "mean_top_k_chosen": sum(o.top_k_chosen for o in outcomes) / len(outcomes),
            "mean_chunks_shown": sum(o.chunks_shown for o in outcomes) / len(outcomes),
        }
    )

    return PipelineResult(
        config=config,
        outcomes=outcomes,
        llm_backed=llm_backed,
        metrics=numbers,
        gate_failures=hard_gate_failures(scores),
    )


def _ask(graph, question: EvalQuestion, until_chapter: int, until_time_seconds: float) -> PipelineOutcome:
    started = perf_counter()
    final = graph.invoke(
        new_query_state(
            query=question.question,
            content_id="eval",
            until_chapter=until_chapter,
            until_time_seconds=until_time_seconds,
        )
    )
    elapsed = perf_counter() - started

    answer = final.get("answer", "")
    context = final.get("context_chunks") or []
    return PipelineOutcome(
        question=question.question,
        answer=answer,
        scores=score_answer(answer, context, question, until_chapter, until_time_seconds),
        requeried=bool(final.get("requery_count")),
        retried=bool(final.get("retry_count")),
        disclaimed=DISCLAIMER in answer,
        no_content=answer == NO_CONTENT_MESSAGE,
        top_k_chosen=int(final.get("top_k", 0)),
        chunks_shown=len(context),
        seconds=elapsed,
    )


def _rate(outcomes: Sequence[PipelineOutcome], attribute: str) -> float:
    return sum(1 for o in outcomes if getattr(o, attribute)) / len(outcomes)


def format_pipeline(result: PipelineResult) -> str:
    """One block, with the caveat attached rather than left to the reader.

    The `scripted` warning is printed every time rather than once in a docstring, because the
    number most likely to be quoted out of context is `key_fact_recall` and against a fake it
    measures the fake.
    """
    lines = [f"pipeline: {result.label()}   ({len(result.outcomes)} question-variants)"]
    if not result.llm_backed:
        lines.append(
            "  scripted model: citation/spoiler/coverage numbers are real; key_fact_recall and\n"
            "  faithfulness measure the stand-in, not a model. Use --real-llm for those."
        )
    lines.append("")
    for name, value in result.metrics.items():
        lines.append(f"  {name:32} {value:>8.3f}")

    if result.gate_failures:
        lines.append("\n  HARD GATE FAILURES:")
        lines.extend(f"    {problem}" for problem in result.gate_failures)
    else:
        lines.append("\n  hard gates: citation_validity and spoiler_compliance both 1.00")
    return "\n".join(lines)
