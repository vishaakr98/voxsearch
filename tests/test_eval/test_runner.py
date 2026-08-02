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
