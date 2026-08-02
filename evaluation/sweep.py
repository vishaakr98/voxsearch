from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

from app.nodes.chunking.chunk import Segment
from app.nodes.embedding.embed import Embedder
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
        results.append(run_eval(segments, dataset, config, embedders[config.embedding_model]))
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
        f"{'config':<24} {'chunks':>6} {'hit@1':>6} {'rand@1':>7} "
        f"{'hit@5':>6} {'rand@5':>7} {'lift@5':>7} {'MRR':>6} {'P@5':>6} {'clf':>5}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        lift = result.hit_at[5] - result.random_hit_at[5]
        lines.append(
            f"{result.config.label():<24} {result.corpus_chunks:>6} "
            f"{result.hit_at[1]:>6.2f} {result.random_hit_at[1]:>7.2f} "
            f"{result.hit_at[5]:>6.2f} {result.random_hit_at[5]:>7.2f} {lift:>+7.2f} "
            f"{result.mrr:>6.2f} {result.precision_at_5:>6.2f} "
            f"{result.classifier_accuracy:>5.2f}"
        )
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
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    segments = load_segments(dataset.fixture)

    problems = validate_dataset(dataset, segments)
    if problems:
        print("dataset validation failed:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    configs = grid(
        chunk_size=[int(v) for v in args.chunk_sizes.split(",")],
        overlap_ratio=[float(v) for v in args.overlap_ratios.split(",")],
    )
    results = sweep(segments, dataset, configs)

    print(f"{len(dataset.questions)} questions, book_id={dataset.book_id}\n")
    print(format_table(results))
    if any(result.unanswerable for result in results):
        print("\nunanswerable (labelling bugs, excluded from scores):")
        for question in results[0].unanswerable:
            print(f"  - {question}")
    if args.failures:
        print()
        print(format_failures(results[0]))
        print()
        print(format_misclassifications(results[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
