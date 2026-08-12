from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

from app.nodes.chunking.chunk import Segment
from app.nodes.embedding.embed import Embedder
from langchain_core.language_models import BaseChatModel

from app.services.llm_service import get_llm, llm_available
from evaluation.dataset import DATASET_DIR, EvalDataset, load_dataset, validate_dataset
from evaluation.runner import EvalConfig, EvalResult, run_eval

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_segments(fixture: str | Path) -> list[Segment]:
    path = Path(fixture)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    payload = json.loads(path.read_text())
    return [Segment(**item) for item in payload["segments"]]


def sweep(
    segments: Sequence[Segment],
    dataset: EvalDataset,
    configs: Iterable[EvalConfig],
    llm: BaseChatModel | None = None,
) -> list[EvalResult]:
    """Runs one evaluation per config, reusing the embedder whenever the model is unchanged.

    Loading the model dominates runtime, so caching it is what makes a grid of a dozen
    configs practical rather than a coffee break.
    """
    results: list[EvalResult] = []
    embedders: dict[str, Embedder] = {}
    for config in configs:
        if config.embedding_model not in embedders:
            embedders[config.embedding_model] = Embedder(model_name=config.embedding_model)
        results.append(
            run_eval(segments, dataset, config, embedders[config.embedding_model], llm=llm)
        )
    return results


def grid(**axes: Sequence) -> list[EvalConfig]:
    keys = list(axes)
    return [EvalConfig(**dict(zip(keys, values))) for values in product(*axes.values())]


def format_table(results: Sequence[EvalResult]) -> str:
    """Every score sits beside its random baseline.

    A retriever's number means nothing on its own: on a small corpus, retrieving k of n is a
    large slice of everything, so chance alone scores well. The lift column is the only
    figure worth reading.
    """
    header = (
        f"{'config':<26} {'chunks':>6} {'hit@1':>6} {'rand@1':>7} "
        f"{'hit@5':>6} {'rand@5':>7} {'MRR':>6} {'P@5':>6} {'s/query':>8}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        lines.append(
            f"{result.config.label():<26} {result.corpus_chunks:>6} "
            f"{result.hit_at[1]:>6.2f} {result.random_hit_at[1]:>7.2f} "
            f"{result.hit_at[5]:>6.2f} {result.random_hit_at[5]:>7.2f} "
            f"{result.mrr:>6.2f} {result.precision_at_5:>6.2f} {result.mean_seconds:>8.2f}"
        )
    return "\n".join(lines)


def format_ablation(baseline: EvalResult, treatment: EvalResult) -> str:
    """States the cost alongside the benefit, because a component that improves quality at
    unacceptable latency is still the wrong choice."""
    lines = [
        f"ablation: {treatment.config.label()} vs {baseline.config.label()}",
        f"{'metric':<14} {'without':>9} {'with':>9} {'delta':>9}",
        "-" * 44,
    ]

    def row(name, before, after, fmt="{:>9.2f}"):
        delta = after - before
        lines.append(
            f"{name:<14} {fmt.format(before)} {fmt.format(after)} {delta:>+9.2f}"
        )

    for k in (1, 3, 5):
        row(f"hit@{k}", baseline.hit_at[k], treatment.hit_at[k])
    row("MRR", baseline.mrr, treatment.mrr)
    row("precision@5", baseline.precision_at_5, treatment.precision_at_5)
    row("nDCG@5", baseline.ndcg_at_5, treatment.ndcg_at_5)
    row("seconds/query", baseline.mean_seconds, treatment.mean_seconds)

    row("classifier acc", baseline.classifier_accuracy, treatment.classifier_accuracy)

    # Split rather than combined, and never `or`.
    #
    # This line used to read `mrr > baseline or classifier_accuracy > baseline`, which as a
    # human-readable sentence is fine and as a go/no-go gate is a rubber stamp: an arm where
    # retrieval got *worse* and classification happened to tick up reads as "improved". Both
    # ablations this harness exists to run — reranking and LLM classification — are exactly the
    # shape that would slip through, since each moves one of the two numbers.
    #
    # Reported separately so a mixed result has to be read as mixed, which is what it is.
    retrieval = treatment.mrr - baseline.mrr
    classification = treatment.classifier_accuracy - baseline.classifier_accuracy
    cost = treatment.mean_seconds - baseline.mean_seconds

    if retrieval > 0 and classification >= 0:
        verdict = "improved"
    elif retrieval < 0 and classification <= 0:
        verdict = "regressed"
    elif retrieval == 0 and classification == 0:
        verdict = "no change"
    else:
        verdict = "mixed — retrieval and classification disagree"

    lines.append(
        f"\nverdict: {verdict} (MRR {retrieval:+.3f}, classifier {classification:+.3f}), "
        f"at {cost:+.1f}s per query"
    )
    # n=12: one question flipping is 8.3 points of hit@k, and the 95% interval around an observed
    # 0.75 is roughly [0.43, 0.95]. A mean delta smaller than two questions is not evidence.
    if 0 < abs(retrieval) < 0.17:
        lines.append("         underpowered: a delta this small is within noise at n=12")
    return "\n".join(lines)


def format_failures(result: EvalResult) -> str:
    """Aggregates say retrieval failed; only per-question output says why."""
    lines = [f"failures for {result.config.label()}:"]
    interesting = [
        outcome
        for outcome in result.per_question
        if outcome.missed_entirely or not outcome.within_chosen_top_k
    ]
    if not interesting:
        lines.append("  none — every answer landed inside the chosen top_k")
        return "\n".join(lines)

    for outcome in interesting:
        rank = "not in top 10" if outcome.missed_entirely else f"rank {outcome.first_hit_rank}"
        lines.append(
            f"  {outcome.question[:62]!r}\n"
            f"    answer at {rank}, but top_k={outcome.chosen_top_k} "
            f"({outcome.query_type_predicted}, expected {outcome.query_type_expected})"
        )
        for score, chapter, text in outcome.retrieved[:3]:
            lines.append(f"      {score:.3f} ch{chapter} {text}")
    return "\n".join(lines)


def format_misclassifications(result: EvalResult) -> str:
    wrong = [o for o in result.per_question if o.query_type_predicted != o.query_type_expected]
    if not wrong:
        return "classifier: every query type predicted correctly"
    lines = [f"classifier misses ({len(wrong)}/{result.scored}):"]
    for outcome in wrong:
        lines.append(
            f"  {outcome.question[:62]!r}\n"
            f"    predicted {outcome.query_type_predicted}, expected "
            f"{outcome.query_type_expected} -> top_k={outcome.chosen_top_k}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep retrieval parameters against a dataset.")
    parser.add_argument("--dataset", default=str(DATASET_DIR / "kessel_point.json"))
    parser.add_argument("--chunk-sizes", default="128,192,254")
    parser.add_argument("--overlap-ratios", default="0.20")
    parser.add_argument("--failures", action="store_true", help="show per-question failures")
    parser.add_argument(
        "--track",
        nargs="?",
        const="",
        metavar="TRACKING_URI",
        help="log each run to MLflow; pass a URI or omit for the local ./mlruns directory",
    )
    parser.add_argument(
        "--ablate-rerank",
        action="store_true",
        help="run each config with and without LLM re-ranking and report the delta",
    )
    parser.add_argument(
        "--ablate-analysis",
        action="store_true",
        help="run each config with and without LLM query classification and report the delta",
    )
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    segments = load_segments(dataset.fixture)

    problems = validate_dataset(dataset, segments)
    if problems:
        print("dataset validation failed:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    axes = {
        "chunk_size": [int(v) for v in args.chunk_sizes.split(",")],
        "overlap_ratio": [float(v) for v in args.overlap_ratios.split(",")],
    }
    llm = None
    if args.ablate_rerank or args.ablate_analysis:
        llm = get_llm()
        if not llm_available(llm):
            print("no LLM reachable; cannot run an ablation")
            return 1
        if args.ablate_rerank:
            axes["rerank"] = [False, True]
        if args.ablate_analysis:
            axes["llm_analysis"] = [False, True]

    configs = grid(**axes)
    results = sweep(segments, dataset, configs, llm=llm)

    print(f"{len(dataset.questions)} questions, content_id={dataset.content_id}\n")
    print(format_table(results))
    if any(result.unanswerable for result in results):
        print("\nunanswerable (labelling bugs, excluded from scores):")
        for question in results[0].unanswerable:
            print(f"  - {question}")

    if args.ablate_rerank:
        for baseline, treatment in pair_by(results, "rerank"):
            print()
            print(format_ablation(baseline, treatment))
    if args.ablate_analysis:
        for baseline, treatment in pair_by(results, "llm_analysis"):
            print()
            print(format_ablation(baseline, treatment))
            print(format_misclassifications(baseline))
            print(format_misclassifications(treatment))

    if args.failures:
        print()
        print(format_failures(results[0]))
        print()
        print(format_misclassifications(results[0]))

    if args.track is not None:
        from evaluation.tracking import EXPERIMENT, log_results

        logged = log_results(results, args.track or None)
        if logged:
            print(f"\nlogged {logged} run(s) to MLflow experiment {EXPERIMENT!r}")
    return 0


def pair_by(results: Sequence[EvalResult], flag: str) -> list[tuple[EvalResult, EvalResult]]:
    """Matches each result with its twin differing only in `flag`, so the delta isolates it."""

    def key(result):
        config = result.config
        return tuple(
            getattr(config, name)
            for name in ("chunk_size", "overlap_ratio", "rerank", "llm_analysis")
            if name != flag
        )

    without = {key(r): r for r in results if not getattr(r.config, flag)}
    return [
        (without[key(r)], r)
        for r in results
        if getattr(r.config, flag) and key(r) in without
    ]


if __name__ == "__main__":
    raise SystemExit(main())
