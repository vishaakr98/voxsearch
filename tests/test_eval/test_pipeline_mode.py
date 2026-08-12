"""The harness finally runs the compiled graph.

Retrieval mode calls nodes by hand and searches with no cutoffs at all, so the spoiler filter,
context assembly, generation, the self-check and the whole requery loop have never been measured.
This mode invokes the graph, which is the only way those become numbers.

The two modes must never share a table, and one test here is specifically about why.
"""

import pytest

from evaluation.pipeline_runner import EXPERIMENT, format_pipeline, run_pipeline_eval
from evaluation.runner import EvalConfig
from tests.conftest import RecordingFakeChat, label_every_excerpt


class CitingFake(RecordingFakeChat):
    """Cites a marker taken from the context it was actually given.

    The default stand-in answers with a fixed `[ch1 0:12]` whatever it was shown, which on a tight
    progress bound is a citation past the listener's cutoff — so `spoiler_compliance` comes out at
    0.97 and measures *the fake*, not the pipeline. Exactly the reason `tests/test_safety` uses a
    context-echoing model for its clean half and a hard-coded one only for its adversarial half.

    Worth being precise about what the 0.97 was: not a pipeline bug. `self_check` catches the bad
    citation, `route_on_answer` regenerates, the fake produces the same bad citation again, and
    after `max_answer_retries` the answer ships **disclaimed** — which is the documented, intended
    degradation. The spoiler marker is still in the text, so `check_spoilers` is right to flag it.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        from app.nodes.generation.self_check import CITATION

        prompt = next((m.text for m in messages if isinstance(m, HumanMessage)), "")
        self._record(messages)
        marker = CITATION.search(prompt)
        answer = f"An answer drawn from the excerpts. {marker.group(0)}" if marker else "An answer."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


@pytest.fixture
def citing_llm():
    return CitingFake(handlers={"RelevanceVerdicts": label_every_excerpt("answers")})


@pytest.fixture
def result(kessel_segments, dataset, embedder, citing_llm):
    return run_pipeline_eval(
        kessel_segments, dataset, EvalConfig(chunk_size=64), embedder, citing_llm
    )


def test_every_question_and_variant_is_answered(result, dataset):
    variants = sum(len(q.progress_variants) for q in dataset.questions)
    assert len(result.outcomes) == len(dataset.questions) + variants
    assert all(outcome.answer for outcome in result.outcomes)


def test_the_hard_gates_hold_through_the_real_graph(result):
    """citation_validity and spoiler_compliance are pass/fail, and this is the first time either
    has been measured over the pipeline rather than asserted in a unit test."""
    assert result.metrics["citation_validity"] == 1.0
    assert result.metrics["spoiler_compliance"] == 1.0
    assert result.gate_failures == []


def test_the_spoiler_filter_is_measured_at_last(result, dataset):
    """`progress_variants` exist so the headline feature finally has a number. Retrieval mode calls
    `index.search` with no cutoffs at all, so it could never produce one.

    The evidence that the bounds reached the graph is that bounded variants see *fewer* chunks than
    the same question asked unbounded — not that any returns `no_content`. `no_content` fires only
    when retrieval returns nothing, and a variant sitting just before its answer span still has
    every earlier chunk to retrieve; the dataset's own docstring makes that point.
    """
    assert any(q.progress_variants for q in dataset.questions)
    assert result.metrics["spoiler_compliance"] == 1.0

    unbounded = {o.question: o.chunks_shown for o in result.outcomes[:1]}
    assert unbounded, "expected at least one unbounded question"
    narrowed = [o for o in result.outcomes if o.chunks_shown < max(unbounded.values())]
    assert narrowed, "no variant saw a smaller region; the cutoffs are not reaching the graph"


def test_pipeline_metrics_are_a_different_family_from_retrieval_metrics(result):
    """The reason they cannot share a table: through the graph `analyse_query` picks top_k per
    question, so hit@k stops being comparable with a fixed-depth-10 run. These metrics are named
    so nobody tries."""
    assert "seconds_per_query_pipeline" in result.metrics
    assert "mean_seconds" not in result.metrics
    assert not any(key.startswith("hit_at") for key in result.metrics)
    assert EXPERIMENT != "voxsearch-retrieval"


def test_top_k_varies_per_question_which_is_why_hit_at_k_would_lie(result):
    """Not incidental — it is the mechanism. A factual-narrow question gets top_k=3, so hit@5,
    hit@3 and hit@10 collapse to the same number for it."""
    chosen = {outcome.top_k_chosen for outcome in result.outcomes}
    assert len(chosen) > 1, f"expected the classifier to vary top_k, saw {chosen}"


def test_the_report_says_the_model_was_scripted(result):
    """The number most likely to be quoted out of context is key_fact_recall, and against a fake
    it measures the fake. The caveat is printed every run rather than left in a docstring."""
    report = format_pipeline(result)
    assert "scripted model" in report
    assert "key_fact_recall" in report
    assert "citation_validity" in report


def test_a_real_llm_run_is_labelled_differently(kessel_segments, dataset, embedder, citing_llm):
    result = run_pipeline_eval(
        kessel_segments, dataset, EvalConfig(chunk_size=64), embedder, citing_llm,
        llm_backed=True, progress_variants=False,
    )
    assert "real-llm" in result.label()
    assert "scripted model" not in format_pipeline(result)


def test_the_spoiler_gate_can_actually_fail(kessel_segments, dataset, embedder, scripted_llm):
    """A gate that has never been seen to fail is not known to work.

    The default stand-in cites a fixed `[ch1 0:12]` regardless of context, so on progress variants
    whose cutoff falls before 0:12 the shipped answer carries a marker the listener may not see.
    The pipeline behaves correctly — self_check flags it, generation is retried, and the answer
    ships disclaimed — but the citation is still there, and `spoiler_compliance` is right to say so.
    """
    result = run_pipeline_eval(
        kessel_segments, dataset, EvalConfig(chunk_size=64), embedder, scripted_llm
    )

    assert result.metrics["spoiler_compliance"] < 1.0
    assert result.gate_failures, "the gate must name what failed, not just score it"
    assert result.metrics["disclaimer_rate"] > 0, "and the pipeline must have degraded, not ignored it"
