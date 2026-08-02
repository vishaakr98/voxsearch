"""Hand-computed expectations.

A bug in metric code invalidates every conclusion drawn from the harness and never announces
itself, so each value here is worked out by hand rather than by running the code.
"""

import pytest

from evaluation import metrics


def test_hit_at_k_is_presence_not_count():
    assert metrics.hit_at_k([False, True, True], 1) == 0.0
    assert metrics.hit_at_k([False, True, True], 2) == 1.0
    assert metrics.hit_at_k([False, False, False], 10) == 0.0


def test_recall_at_k_is_fraction_of_all_relevant_found():
    # 2 of 3 relevant chunks appear in the top 3
    assert metrics.recall_at_k([True, False, True], 3, total_relevant=3) == pytest.approx(2 / 3)
    assert metrics.recall_at_k([True, False, True], 1, total_relevant=3) == pytest.approx(1 / 3)


def test_recall_and_hit_differ():
    """The distinction RAG write-ups usually blur: one relevant chunk out of four found is a
    full hit but only 25% recall."""
    relevances = [True, False, False]
    assert metrics.hit_at_k(relevances, 3) == 1.0
    assert metrics.recall_at_k(relevances, 3, total_relevant=4) == pytest.approx(0.25)


def test_recall_with_no_relevant_chunks_is_zero_not_an_error():
    assert metrics.recall_at_k([False], 1, total_relevant=0) == 0.0


def test_precision_at_k():
    assert metrics.precision_at_k([True, False, True, False], 4) == pytest.approx(0.5)
    assert metrics.precision_at_k([True, True], 1) == 1.0
    assert metrics.precision_at_k([True], 0) == 0.0


def test_reciprocal_rank_is_one_over_the_first_hit():
    assert metrics.reciprocal_rank([True, False, False]) == pytest.approx(1.0)
    assert metrics.reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank([False, False]) == 0.0


def test_reciprocal_rank_matches_the_phase_one_failure():
    """The measured Phase 1 case: the correct chunk ranked third."""
    assert metrics.reciprocal_rank([False, False, True]) == pytest.approx(0.3333, abs=1e-4)


def test_dcg_uses_a_log_position_discount():
    # positions 1,2,3 -> 1/log2(2), 1/log2(3), 1/log2(4) = 1.0, 0.6309, 0.5
    assert metrics.dcg_at_k([1.0], 1) == pytest.approx(1.0)
    assert metrics.dcg_at_k([0.0, 1.0], 2) == pytest.approx(0.63093, abs=1e-5)
    assert metrics.dcg_at_k([0.0, 0.0, 1.0], 3) == pytest.approx(0.5)


def test_ndcg_is_one_when_relevant_chunks_come_first():
    assert metrics.ndcg_at_k([1.0, 1.0, 0.0], 3, total_relevant=2) == pytest.approx(1.0)


def test_ndcg_penalises_late_relevant_chunks():
    perfect = metrics.ndcg_at_k([1.0, 0.0, 0.0], 3, total_relevant=1)
    late = metrics.ndcg_at_k([0.0, 0.0, 1.0], 3, total_relevant=1)
    assert perfect == pytest.approx(1.0)
    assert late == pytest.approx(0.5)
    assert late < perfect


def test_ndcg_without_relevant_chunks_is_zero():
    assert metrics.ndcg_at_k([0.0, 0.0], 2, total_relevant=0) == 0.0


def test_random_baseline_on_a_small_corpus_is_alarmingly_high():
    """17 chunks, 1 relevant, retrieve 5 -> 5/17 by luck alone. The reason absolute scores
    on the fixture cannot be trusted."""
    assert metrics.random_hit_at_k(17, 1, 5) == pytest.approx(5 / 17, abs=1e-6)


def test_random_baseline_on_a_realistic_corpus_is_negligible():
    assert metrics.random_hit_at_k(3000, 1, 5) < 0.002


def test_random_baseline_is_certain_when_relevant_chunks_outnumber_the_gap():
    assert metrics.random_hit_at_k(6, 3, 5) == 1.0


def test_random_baseline_handles_degenerate_input():
    assert metrics.random_hit_at_k(0, 1, 5) == 0.0
    assert metrics.random_hit_at_k(10, 0, 5) == 0.0
    assert metrics.random_hit_at_k(10, 1, 0) == 0.0


def test_mean_of_nothing_is_zero():
    assert metrics.mean([]) == 0.0
    assert metrics.mean([1.0, 0.0]) == pytest.approx(0.5)
