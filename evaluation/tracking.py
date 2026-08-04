from __future__ import annotations

import logging
from typing import Sequence

from evaluation.runner import EvalResult

logger = logging.getLogger(__name__)

EXPERIMENT = "voxsearch-retrieval"


def log_results(results: Sequence[EvalResult], tracking_uri: str | None = None) -> int:
    """Records each evaluation as an MLflow run. Returns how many were logged.

    Optional by design: MLflow is a heavy dependency and an evaluation must not require a tracking
    server to run. An import failure or an unreachable server degrades to a warning, because losing
    the record of a sweep is worse than losing the sweep itself only if the sweep still completes.
    """
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed; results not tracked")
        return 0

    try:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
    except Exception as error:  # noqa: BLE001 - tracking must never fail the evaluation
        logger.warning("could not reach the MLflow tracking server: %s", error)
        return 0

    logged = 0
    for result in results:
        try:
            _log_one(mlflow, result)
            logged += 1
        except Exception as error:  # noqa: BLE001
            logger.warning("could not log %s: %s", result.config.label(), error)
    return logged


def _log_one(mlflow, result: EvalResult) -> None:
    with mlflow.start_run(run_name=result.config.label()):
        mlflow.log_params(
            {
                "chunk_size": result.config.chunk_size,
                "overlap_ratio": result.config.overlap_ratio,
                "embedding_model": result.config.embedding_model,
                "rerank": result.config.rerank,
                "llm_analysis": result.config.llm_analysis,
                "corpus_chunks": result.corpus_chunks,
                "questions": result.scored,
            }
        )
        metrics = {
            "mrr": result.mrr,
            "precision_at_5": result.precision_at_5,
            "ndcg_at_5": result.ndcg_at_5,
            "classifier_accuracy": result.classifier_accuracy,
            "seconds_per_query": result.mean_seconds,
            "unanswerable": len(result.unanswerable),
        }
        for k, value in result.hit_at.items():
            metrics[f"hit_at_{k}"] = value
        for k, value in result.recall_at.items():
            metrics[f"recall_at_{k}"] = value
        # The random baseline is logged as a metric, not a note: a hit@k without the chance level
        # beside it is uninterpretable, and a tracking table that omits it invites false confidence
        # months later when the context is gone.
        for k, value in result.random_hit_at.items():
            metrics[f"random_hit_at_{k}"] = value
            metrics[f"lift_at_{k}"] = result.hit_at[k] - value
        mlflow.log_metrics(metrics)

        mlflow.log_text(_per_question_report(result), "per_question.txt")


def _per_question_report(result: EvalResult) -> str:
    """Aggregates say a configuration scored poorly; only this says which questions failed."""
    lines = [f"{result.config.label()} — {result.scored} questions", ""]
    for outcome in result.per_question:
        rank = "MISS" if outcome.missed_entirely else f"rank {outcome.first_hit_rank}"
        flag = "" if outcome.within_chosen_top_k else "  [outside chosen top_k]"
        lines.append(
            f"{rank:<8} top_k={outcome.chosen_top_k:<3} "
            f"{outcome.query_type_predicted}/{outcome.query_type_expected}{flag}\n"
            f"         {outcome.question}"
        )
    return "\n".join(lines)
