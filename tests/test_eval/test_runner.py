import pytest

from evaluation.dataset import DATASET_DIR, AnswerSpan, EvalDataset, EvalQuestion, load_dataset
from evaluation.runner import CUTOFFS, EvalConfig, run_eval
from evaluation.sweep import format_failures, format_table, grid


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET_DIR / "kessel_point.json")


@pytest.fixture(scope="module")
def result(kessel_segments, dataset, embedder):
    return run_eval(kessel_segments, dataset, EvalConfig(chunk_size=64, overlap_ratio=0.20), embedder)


def test_overlap_tokens_derive_from_the_ratio():
    assert EvalConfig(chunk_size=254, overlap_ratio=0.20).overlap_tokens == 50
    assert EvalConfig(chunk_size=128, overlap_ratio=0.25).overlap_tokens == 32


def test_every_question_was_scored(result, dataset):
    assert result.scored == len(dataset.questions)
    assert result.unanswerable == ()


def test_metrics_are_bounded_and_monotonic_in_k(result):
    for k in CUTOFFS:
        assert 0.0 <= result.hit_at[k] <= 1.0
        assert 0.0 <= result.recall_at[k] <= 1.0
    hits = [result.hit_at[k] for k in CUTOFFS]
    assert hits == sorted(hits), "hit@k cannot decrease as k grows"


def test_random_baseline_is_reported_at_every_cutoff(result):
    assert set(result.random_hit_at) == set(CUTOFFS)
    assert all(0.0 < value <= 1.0 for value in result.random_hit_at.values())


def test_random_baseline_grows_with_k(result):
    baselines = [result.random_hit_at[k] for k in CUTOFFS]
    assert baselines == sorted(baselines)


def test_retrieval_beats_chance_on_the_fixture(result):
    assert result.hit_at[5] > result.random_hit_at[5]
    assert result.hit_at[1] > result.random_hit_at[1]


def test_per_question_outcomes_are_recorded(result, dataset):
    assert len(result.per_question) == len(dataset.questions)
    for outcome in result.per_question:
        assert outcome.total_relevant > 0
        assert outcome.chosen_top_k > 0
        if outcome.first_hit_rank is not None:
            assert 1 <= outcome.first_hit_rank <= 10


def test_unanswerable_questions_are_excluded_not_counted_as_misses(kessel_segments, embedder):
    """A labelling bug must not look like a retrieval failure."""
    broken = EvalDataset(
        "kessel-point",
        (
            EvalQuestion("impossible", (AnswerSpan(1, 89.0, 90.0),), "none"),
            EvalQuestion(
                "How many people survived the wreck?", (AnswerSpan(2, 138.9, 145.3),), "nine"
            ),
        ),
    )
    result = run_eval(kessel_segments, broken, EvalConfig(chunk_size=64), embedder)
    assert result.scored == 1
    assert result.unanswerable == ("impossible",)


def test_classifier_accuracy_is_measured(result):
    assert 0.0 <= result.classifier_accuracy <= 1.0


def test_grid_expands_the_cartesian_product():
    configs = grid(chunk_size=[64, 128], overlap_ratio=[0.1, 0.2])
    assert len(configs) == 4
    assert {(c.chunk_size, c.overlap_ratio) for c in configs} == {
        (64, 0.1), (64, 0.2), (128, 0.1), (128, 0.2)
    }


def test_table_renders_one_row_per_config(result):
    table = format_table([result, result])
    assert len(table.splitlines()) == 4
    assert "hit@1" in table


def test_failure_report_names_questions_or_says_none(result):
    report = format_failures(result)
    assert report.startswith("failures for")
    assert "none" in report or "answer at" in report


def test_config_label_marks_the_rerank_arm():
    assert "+rerank" in EvalConfig(rerank=True).label()
    assert "+rerank" not in EvalConfig(rerank=False).label()


def test_rerank_without_an_llm_is_a_configuration_error(kessel_segments, dataset, embedder):
    with pytest.raises(ValueError, match="no llm was supplied"):
        run_eval(kessel_segments, dataset, EvalConfig(chunk_size=64, rerank=True), embedder)


def test_grid_can_expand_the_rerank_axis():
    configs = grid(chunk_size=[64], overlap_ratio=[0.2], rerank=[False, True])
    assert [c.rerank for c in configs] == [False, True]


def test_pairing_matches_each_arm_to_its_twin(kessel_segments, dataset, embedder, scripted_llm):
    from evaluation.sweep import pair_by

    configs = grid(chunk_size=[64], overlap_ratio=[0.2], rerank=[False, True])
    results = [run_eval(kessel_segments, dataset, c, embedder, llm=scripted_llm) for c in configs]
    pairs = pair_by(results, "rerank")

    assert len(pairs) == 1
    baseline, treatment = pairs[0]
    assert baseline.config.rerank is False
    assert treatment.config.rerank is True


def test_ablation_report_states_both_benefit_and_cost(kessel_segments, dataset, embedder, scripted_llm):
    from evaluation.sweep import format_ablation

    baseline = run_eval(kessel_segments, dataset, EvalConfig(chunk_size=64), embedder)
    treatment = run_eval(
        kessel_segments, dataset, EvalConfig(chunk_size=64, rerank=True), embedder, llm=scripted_llm
    )
    report = format_ablation(baseline, treatment)

    assert "hit@1" in report
    assert "seconds/query" in report
    assert "verdict:" in report


def test_reranking_that_drops_the_answer_lowers_hit_at_k(kessel_segments, dataset, embedder):
    """The ablation must be able to show harm, not just benefit — a filter that discards correct
    chunks has to score worse, or the measurement is worthless."""
    from tests.conftest import RecordingFakeChat, label_every_excerpt

    destructive = RecordingFakeChat(handlers={"RelevanceVerdicts": label_every_excerpt("irrelevant")})
    baseline = run_eval(kessel_segments, dataset, EvalConfig(chunk_size=64), embedder)
    treatment = run_eval(
        kessel_segments, dataset, EvalConfig(chunk_size=64, rerank=True), embedder, llm=destructive
    )

    assert baseline.hit_at[5] > 0
    assert treatment.hit_at[5] == 0.0
    assert treatment.mrr < baseline.mrr


# ---------------------------------------------------------------- the ablation verdict is a gate


def _result(mrr: float, classifier: float, seconds: float = 1.0):
    """A minimal EvalResult stand-in: format_ablation reads only these fields."""
    from types import SimpleNamespace

    return SimpleNamespace(
        config=SimpleNamespace(label=lambda: "stub"),
        hit_at={1: 0.5, 3: 0.5, 5: 0.5},
        mrr=mrr,
        precision_at_5=0.5,
        ndcg_at_5=0.5,
        mean_seconds=seconds,
        classifier_accuracy=classifier,
    )


def test_a_mixed_ablation_is_not_reported_as_an_improvement():
    """The bug this replaces: the verdict was `mrr > baseline OR classifier > baseline`.

    As prose that is defensible. As a go/no-go gate it is a rubber stamp — and it is a rubber
    stamp for exactly the two ablations this harness exists to run, since reranking moves MRR and
    LLM classification moves classifier accuracy, so each has a free pass on the other's number.
    An arm where retrieval got worse must never read as "improved".
    """
    from evaluation.sweep import format_ablation

    report = format_ablation(_result(mrr=0.80, classifier=0.90), _result(mrr=0.60, classifier=0.95))

    assert "improved" not in report
    assert "mixed" in report


def test_a_clear_improvement_still_reads_as_improved():
    from evaluation.sweep import format_ablation

    report = format_ablation(_result(mrr=0.60, classifier=0.90), _result(mrr=0.85, classifier=0.92))
    assert "improved" in report


def test_a_clear_regression_reads_as_regressed():
    from evaluation.sweep import format_ablation

    report = format_ablation(_result(mrr=0.85, classifier=0.92), _result(mrr=0.60, classifier=0.90))
    assert "regressed" in report


def test_a_delta_smaller_than_two_questions_is_labelled_underpowered():
    """With 12 questions one flip is 0.083. Publishing a mean delta below ~0.17 as a finding is
    how an underpowered dataset produces confident nonsense."""
    from evaluation.sweep import format_ablation

    report = format_ablation(_result(mrr=0.750, classifier=0.90), _result(mrr=0.790, classifier=0.90))
    assert "underpowered" in report
