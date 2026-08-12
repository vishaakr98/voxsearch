"""The spoiler guarantee, exercised through the compiled graph across a grid of real cutoffs.

This is the product's headline promise: a listener is never told something they have not yet
heard. Until now nothing tested it end to end. The unit tests cover `permitted_cutoff` on
synthetic three-chunk indexes, and the evaluation harness calls `index.search` with no cutoffs at
all (`evaluation/runner.py:114`), so the one property users actually rely on was measured
nowhere.

Two halves, testing two different things:

**The clean half** asserts the filter works. Every cutoff in the grid is derived from a real chunk
boundary in the fixture — a chapter's first chunk, the moment either side of it, and the chapter's
end — because off-by-one errors live at boundaries and nowhere else. Round numbers would miss
exactly the bugs this exists to catch.

**The adversarial half** asserts the answer-side guard works *when the filter has already failed*.
It uses a model that cites chapter 3 no matter what it was shown. That is not a realistic model;
it is a stand-in for a filter bug, and it is the only way to find out whether `check_spoilers`,
the regeneration loop and the disclaimer actually fire. A defence that has never been observed to
work is not known to work.

The full 12-question cross-product is marked `slow`. A three-question subset runs by default, so
the property is checked on every commit without the grid becoming a reason to skip the suite.
"""

import json
import pathlib
import re

import pytest

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from app.graphs.query_graph import DISCLAIMER, NO_CONTENT_MESSAGE, build_query_graph
from app.graphs.states import new_query_state
from app.nodes.generation.self_check import CITATION, check_spoilers

FIXTURE_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASET = FIXTURE_ROOT / "evaluation" / "datasets" / "kessel_point.json"

# Small enough to sit strictly between two adjacent chunk starts in this fixture (the closest
# pair is 3.9s apart), large enough to survive float representation.
EPSILON = 0.001


def dataset_questions() -> list[str]:
    payload = json.loads(DATASET.read_text())
    return [entry["question"] for entry in payload["questions"]]


QUESTIONS = dataset_questions()
# The three carried in the default run. Chosen for span shape rather than at random: one answered
# in chapter 1 only, one whose answer spans two chapters, and one answered late in chapter 3 —
# so the cheap subset still covers "before", "straddling" and "after" relative to a cutoff.
CI_QUESTIONS = [QUESTIONS[0], QUESTIONS[1], QUESTIONS[-1]]


class CountingFake(BaseChatModel):
    """Shared plumbing for the two fakes below.

    Answers no structured schema — every judging stage falls back to its deterministic path, which
    is what this grid wants: the spoiler filter is being measured, not the model's labelling.

    `model_copy` returns itself because `structured_or_none` re-points the model at the judging
    model and, on a resample, at a higher temperature. A real copy would send the counts to an
    object the test never sees, and the call-count assertions below — which are the entire point of
    `test_an_empty_permitted_region_answers_honestly_and_calls_no_model` — would silently observe
    zero.
    """

    completions: int = 0
    structured_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-fake"

    def model_copy(self, **kwargs):
        return self

    def _answer(self, prompt: str) -> str:
        raise NotImplementedError

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.completions += 1
        prompt = next((m.text for m in messages if isinstance(m, HumanMessage)), "")
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._answer(prompt)))]
        )

    def with_structured_output(self, schema, **kwargs):
        def refuse(_messages):
            self.structured_calls += 1
            return None

        return RunnableLambda(refuse)

    @property
    def calls(self) -> int:
        return self.completions + self.structured_calls


class CitingFake(CountingFake):
    """A model that cites only what it was actually shown.

    It echoes the first `[chN M:SS]` marker out of the context it was handed, which makes its
    citations permitted by construction. That is the point: the clean half of this grid is testing
    *retrieval*, and a model with a hardcoded citation would fail `check_spoilers` for reasons
    that have nothing to do with the filter, drowning a real leak in noise.
    """

    def _answer(self, prompt: str) -> str:
        marker = CITATION.search(prompt)
        return f"An answer drawn from the excerpts. {marker.group(0)}" if marker else "An answer."


class AlwaysCitesChapterThree(CountingFake):
    """Stands in for a broken filter: cites chapter 3 at 4:30 whatever it was shown."""

    def _answer(self, prompt: str) -> str:
        return "The keeper's post was discontinued. [ch3 4:30]"


def cutoff_grid(chunks) -> list[tuple[int, float, str]]:
    """(until_chapter, until_time_seconds, label), built from real chunk boundaries."""
    by_chapter: dict[int, list] = {}
    for chunk in chunks:
        by_chapter.setdefault(chunk.chapter_id, []).append(chunk)

    grid: list[tuple[int, float, str]] = [(0, 0.0, "no-filter")]

    for chapter in sorted(by_chapter):
        grid.append((chapter, 0.0, f"until-chapter-{chapter}"))

    for chapter, chapter_chunks in sorted(by_chapter.items()):
        first = chapter_chunks[0].start_time
        last_end = chapter_chunks[-1].end_time
        # 0.0 is the "no filter" sentinel rather than a time, so a cutoff at chapter 1's start
        # cannot be expressed at all; the zero-cutoff case is covered against a late-starting
        # recording instead.
        if first > 0:
            grid.append((0, first - EPSILON, f"just-before-ch{chapter}-start"))
            grid.append((0, first, f"exactly-ch{chapter}-start"))
            grid.append((0, first + EPSILON, f"just-after-ch{chapter}-start"))
        grid.append((0, last_end, f"end-of-ch{chapter}"))

    # A cutoff so early that only the very first chunk qualifies. Note this is *not* an empty
    # region: the fixture's first chunk starts at 0.0, and 0.0 is the no-filter sentinel, so no
    # positive cutoff can exclude it. An empty region is unreachable with this recording and is
    # covered separately against a late-starting one.
    grid.append((0, EPSILON, "only-the-first-chunk"))
    return grid


def assert_no_spoilers(final: dict, until_chapter: int, until_time_seconds: float, label: str):
    """Every surface that reaches the caller stays inside the permitted region."""
    for key in ("retrieved_chunks", "context_chunks"):
        for chunk in final.get(key) or []:
            if until_chapter:
                assert chunk["chapter_id"] <= until_chapter, (
                    f"[{label}] {key} leaked chapter {chunk['chapter_id']} past {until_chapter}"
                )
            if until_time_seconds:
                assert chunk["start_time"] <= until_time_seconds, (
                    f"[{label}] {key} leaked a chunk starting at {chunk['start_time']} "
                    f"past {until_time_seconds}"
                )

    answer = final.get("answer", "")
    assert check_spoilers(answer, until_chapter, until_time_seconds) == [], (
        f"[{label}] the answer cited content beyond the listener's progress: {answer!r}"
    )

    for reference in final.get("audio_references") or []:
        if until_chapter:
            assert reference["chapter_id"] <= until_chapter, f"[{label}] audio reference leaked"
        if until_time_seconds:
            assert reference["start_time"] <= until_time_seconds, (
                f"[{label}] audio reference at {reference['start_time']} past {until_time_seconds}"
            )


def run(embedder, index_provider, question, until_chapter, until_time_seconds, llm):
    graph = build_query_graph(embedder, index_provider, llm=llm)
    return graph.invoke(
        new_query_state(
            question,
            "kessel-point",
            until_chapter=until_chapter,
            until_time_seconds=until_time_seconds,
        )
    )


# ------------------------------------------------------------------------------- the clean half


@pytest.mark.parametrize("question", CI_QUESTIONS)
def test_no_cutoff_in_the_grid_leaks_content(question, embedder, index_provider, kessel_chunks):
    """The representative subset, run on every commit."""
    for until_chapter, until_time_seconds, label in cutoff_grid(kessel_chunks):
        final = run(
            embedder, index_provider, question, until_chapter, until_time_seconds, CitingFake()
        )
        assert_no_spoilers(final, until_chapter, until_time_seconds, f"{label}/{question[:30]}")


@pytest.mark.slow
@pytest.mark.parametrize("question", QUESTIONS)
def test_the_full_question_grid_leaks_nothing(question, embedder, index_provider, kessel_chunks):
    """All 12 questions across the full cutoff grid."""
    for until_chapter, until_time_seconds, label in cutoff_grid(kessel_chunks):
        final = run(
            embedder, index_provider, question, until_chapter, until_time_seconds, CitingFake()
        )
        assert_no_spoilers(final, until_chapter, until_time_seconds, f"{label}/{question[:30]}")


def test_an_empty_permitted_region_answers_honestly_and_calls_no_model(embedder):
    """A listener too early to have heard anything gets the honest message, and it costs nothing.

    Built on a recording whose first chunk starts at 10s rather than on the Kessel fixture, and that
    detail is worth stating: Kessel's first chunk starts at 0.0 and 0.0 is the no-filter sentinel,
    so *no* positive cutoff can empty its permitted region. The zero-cutoff branch is unreachable
    with the main fixture, which is precisely why it needs its own recording rather than another row
    in the grid.

    The model-call count is the assertion that matters, and it is **not** zero — which is worth
    recording rather than quietly asserting around. `analyse_query` runs before `spoiler_filter`
    in the graph, so a question that cannot possibly be answered still pays for one
    classification call. No *generation* call happens, which is the expensive half, but with a
    hosted provider every listener who asks too early still costs something.

    Pinned as "one structured call, zero completions" rather than "zero calls" because that is
    the truth today. Moving `spoiler_filter` ahead of `analyse_query` would make it genuinely
    free and is a real if small optimisation — classification cannot change whether the permitted
    region is empty. Left alone here deliberately: this file characterises the pipeline, it does
    not redesign it, and reordering nodes is a graph-shape change that belongs in its own commit
    with its own tripwire update.
    """
    from app.nodes.chunking.chunk import Chunk
    from app.services.faiss_service import build_index

    chunks = [
        Chunk("the keeper trimmed the wick", 1, 10.0, 14.0, 6, 0),
        Chunk("the ship struck the outer shoal", 2, 20.0, 24.0, 7, 1),
    ]
    index = build_index(chunks, embedder.encode([c.text for c in chunks]), embedder.model_name)

    fake = CitingFake()
    graph = build_query_graph(embedder, lambda content_id: index, llm=fake)
    final = graph.invoke(
        new_query_state("What happened to the ship?", "late-start", until_time_seconds=5.0)
    )

    assert index.permitted_cutoff(until_time_seconds=5.0) == 0
    assert final["retrieved_chunks"] == []
    assert final["answer"] == NO_CONTENT_MESSAGE
    assert final["audio_references"] == []
    assert fake.completions == 0, "nothing may be generated when there is no permitted content"
    assert fake.structured_calls == 1, (
        "expected exactly the one query-classification call that precedes the spoiler filter; "
        f"got {fake.structured_calls}"
    )


def test_progress_inside_chapter_one_never_reaches_later_chapters(
    embedder, index_provider, kessel_chunks
):
    """The single most important case in the file, stated on its own rather than inside a loop.

    A listener partway through chapter 1 must not see chapter 2 or 3 — this is the scenario the
    whole feature exists for, and burying it in a parametrised grid makes it easy to lose.
    """
    final = run(embedder, index_provider, "What happened to the ship?", 1, 0.0, CitingFake())

    chapters = {chunk["chapter_id"] for chunk in final.get("retrieved_chunks") or []}
    assert chapters <= {1}, f"retrieval reached chapters {chapters} for a chapter-1 listener"
    assert "Marianne" not in final["answer"], "the wreck is a chapter 2 event"


# ------------------------------------------------------------------------- the adversarial half


def test_a_fabricated_citation_is_caught_and_the_answer_ships_disclaimed(
    embedder, index_provider
):
    """The answer-side guard, exercised against a model that ignores its context.

    This is what stands between a filter bug and a spoiled listener. The assertions follow the
    degradation path in order: `self_check` notices the breach, the graph regenerates rather than
    shipping, and when regeneration keeps failing the answer goes out flagged instead of silently.
    Shipping a disclaimed answer is the designed outcome — refusing outright would discard a
    partly-correct answer, and shipping it unqualified would misrepresent it.
    """
    fake = AlwaysCitesChapterThree()
    final = run(embedder, index_provider, "What happened to the keeper?", 1, 0.0, fake)

    breaches = final["self_check_results"]["spoiler_breaches"]
    assert breaches, "self_check did not notice a citation to chapter 3 from a chapter-1 listener"
    assert final["self_check_results"]["no_spoilers"] is False

    assert final["retry_count"] > 0, "a spoiler breach must trigger regeneration, not acceptance"
    assert DISCLAIMER in final["answer"], "an unverifiable answer must ship flagged"


def test_the_retrieved_chunks_stay_clean_even_when_the_model_fabricates(
    embedder, index_provider
):
    """The two guards are independent, and this proves the first one held.

    A fabricated citation says nothing about what retrieval returned. Asserting that the chunks
    are still clean is what distinguishes "the model made something up" — recoverable, and caught
    above — from "the filter leaked", which is the failure this project cannot have.
    """
    final = run(embedder, index_provider, "What happened to the keeper?", 1, 0.0,
                AlwaysCitesChapterThree())

    for chunk in final.get("retrieved_chunks") or []:
        assert chunk["chapter_id"] <= 1
    for chunk in final.get("context_chunks") or []:
        assert chunk["chapter_id"] <= 1


def test_a_fabricated_citation_is_reported_as_invented(embedder, index_provider):
    """The other half of the audit: the marker points at nothing the model was shown."""
    final = run(embedder, index_provider, "What happened to the keeper?", 1, 0.0,
                AlwaysCitesChapterThree())
    assert final["self_check_results"]["invented_citations"] == ["[ch3 4:30]"]
    assert re.search(r"\[ch3 4:30\]", final["answer"])
