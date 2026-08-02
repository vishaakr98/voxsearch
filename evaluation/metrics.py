from __future__ import annotations

from math import comb, log2
from statistics import fmean
from typing import Sequence

Relevances = Sequence[bool]


def hit_at_k(relevances: Relevances, k: int) -> float:
    """Was *any* relevant chunk retrieved in the top k?

    The practical metric for RAG: the generator only needs the answer to be present
    somewhere in its context, not for every relevant chunk to be found. Often reported as
    recall@k in RAG write-ups, which is a different quantity — see recall_at_k.
    """
    return 1.0 if any(relevances[:k]) else 0.0


def recall_at_k(relevances: Relevances, k: int, total_relevant: int) -> float:
    """Textbook recall: what fraction of all relevant chunks appear in the top k."""
    if total_relevant <= 0:
        return 0.0
    return sum(relevances[:k]) / total_relevant


def precision_at_k(relevances: Relevances, k: int) -> float:
    """What fraction of the k returned chunks are relevant.

    Matters because every irrelevant chunk consumes context budget and gives the generator
    something to be misled by.
    """
    if k <= 0:
        return 0.0
    return sum(relevances[:k]) / k


def reciprocal_rank(relevances: Relevances) -> float:
    """1/rank of the first relevant chunk, or 0 if none. Rewards ranking, not just presence."""
    for position, relevant in enumerate(relevances, start=1):
        if relevant:
            return 1.0 / position
    return 0.0


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    return sum(gain / log2(position + 2) for position, gain in enumerate(gains[:k]))


def ndcg_at_k(gains: Sequence[float], k: int, total_relevant: int) -> float:
    """DCG normalised by the best achievable ordering.

    The ideal ranking puts every relevant chunk first, so with binary gains the ideal DCG is
    the first min(k, total_relevant) positions all scoring 1.
    """
    ideal = dcg_at_k([1.0] * min(k, total_relevant), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(gains, k) / ideal


def random_hit_at_k(corpus_size: int, total_relevant: int, k: int) -> float:
    """Probability that k chunks drawn at random include at least one relevant chunk.

    Reported alongside every real score. On a small corpus, retrieving k of n is a large
    fraction of everything, so a meaningless retriever still scores well — without this
    baseline the absolute numbers invite false confidence.
    """
    if corpus_size <= 0 or total_relevant <= 0 or k <= 0:
        return 0.0
    k = min(k, corpus_size)
    irrelevant = corpus_size - total_relevant
    if irrelevant < k:
        return 1.0
    return 1.0 - comb(irrelevant, k) / comb(corpus_size, k)


def mean(values: Sequence[float]) -> float:
    return fmean(values) if values else 0.0
