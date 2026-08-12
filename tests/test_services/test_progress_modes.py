"""Episodic progress: where a prefix comparison stops being merely wrong and becomes permissive.

Under `linear` the permitted region is positions `[0, cutoff)` and "inside the region" and "below
the cutoff" are the same statement. Under `episodic` they are not, and the gap fails in the
dangerous direction: a comparison against the count admits chunks the listener never played. A
leaked chunk looks exactly like a correct answer, and the only person who can detect it is the
listener it was spoiled for — so these tests assert the *predicate*, not the integer.

The fixture is a three-episode podcast whose timestamps restart at 0:00 each episode. That is
data the linear ordering rule rejects outright, which is the point: it is what made the old code
unable to hold this content at all.
"""

import numpy as np
import pytest

from app.nodes.chunking.chunk import Chunk
from app.services.faiss_service import (
    EPISODIC,
    LINEAR,
    NONE,
    ContentIndex,
    SpoilerLeak,
    assert_retrieval_order,
    assert_within_permitted_region,
    build_index,
    load_index,
    save_index,
)


def episode_chunks() -> list[Chunk]:
    """Three episodes, each restarting at 0:00. Two chunks per episode."""
    chunks = []
    for episode in (1, 2, 3):
        for offset, position in ((0.0, 0), (30.0, 1)):
            chunks.append(
                Chunk(
                    text=f"episode {episode} part {position}",
                    chapter_id=episode,
                    start_time=offset,
                    end_time=offset + 30.0,
                    token_count=10,
                    chunk_index=len(chunks),
                )
            )
    return chunks


def linear_chunks() -> list[Chunk]:
    """The same three chapters with content-absolute time, as `assemble_content` produces."""
    chunks = []
    clock = 0.0
    for chapter in (1, 2, 3):
        for _ in range(2):
            chunks.append(
                Chunk(
                    text=f"chapter {chapter} at {clock}",
                    chapter_id=chapter,
                    start_time=clock,
                    end_time=clock + 30.0,
                    token_count=10,
                    chunk_index=len(chunks),
                )
            )
            clock += 30.0
    return chunks


def index_of(chunks, mode) -> ContentIndex:
    vectors = np.eye(len(chunks), 8, dtype="float32")[:, :8]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return build_index(chunks, vectors, "fake", progress_mode=mode)


# --------------------------------------------------------------- the ordering rule is mode-aware


def test_episodic_timestamps_are_rejected_under_linear():
    """This is why episodic content could not exist before: the global rule is correct for a book
    and wrong for a podcast, and it fails loudly rather than silently, which is the right way
    round."""
    with pytest.raises(ValueError, match="content-absolute"):
        assert_retrieval_order(episode_chunks(), LINEAR)


def test_episodic_timestamps_are_accepted_under_episodic():
    assert_retrieval_order(episode_chunks(), EPISODIC) is None


def test_episodic_still_requires_order_within_an_episode():
    """Per-chapter is a relaxation of where the clock may restart, not of whether it runs
    forwards."""
    chunks = episode_chunks()
    chunks[1] = Chunk("backwards", 1, 0.0, 5.0, 10, 1)
    chunks[0] = Chunk("later", 1, 20.0, 25.0, 10, 0)
    with pytest.raises(ValueError, match="decreases within chapter"):
        assert_retrieval_order(chunks, EPISODIC)


def test_episodic_still_requires_chapters_to_be_sorted():
    """Contiguity per chapter is what makes the region expressible as ranges at all."""
    chunks = episode_chunks()
    chunks[0], chunks[-1] = chunks[-1], chunks[0]
    with pytest.raises(ValueError, match="chapter_id decreases"):
        assert_retrieval_order(chunks, EPISODIC)


def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown progress_mode"):
        assert_retrieval_order(linear_chunks(), "somehow")


# --------------------------------------------------------------- linear is bit-for-bit unchanged


@pytest.mark.parametrize(
    "until_chapter,until_time",
    [(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (0, 30.0), (0, 90.0), (2, 45.0)],
)
def test_permitted_count_matches_the_old_cutoff_arithmetic(until_chapter, until_time):
    """The gate for the whole split: under `linear` the new count must equal the integer the old
    `permitted_cutoff` produced, for every bound the suite exercises."""
    from bisect import bisect_right

    chunks = linear_chunks()
    index = index_of(chunks, LINEAR)

    expected = len(chunks)
    if until_chapter > 0:
        expected = min(expected, bisect_right([c.chapter_id for c in chunks], until_chapter))
    if until_time > 0:
        expected = min(expected, bisect_right([c.start_time for c in chunks], until_time))

    assert index.permitted_count(until_chapter, until_time) == expected
    assert index.permitted_cutoff(until_chapter, until_time) == expected


def test_linear_permission_is_still_a_single_prefix_range():
    index = index_of(linear_chunks(), LINEAR)
    assert index.permitted_ranges(2, 0.0) == [(0, 4)]


# --------------------------------------------------------------- episodic: the permissive failure


def test_an_episodic_time_bound_is_relative_to_its_own_episode():
    """The substantive difference. 30s means "30 seconds into episode 2", not "30 seconds into the
    series" — read globally it would permit only the opening of episode 1."""
    index = index_of(episode_chunks(), EPISODIC)

    # Episodes 1 fully, plus episode 2 up to 0:30 (its first chunk starts at 0.0).
    assert index.permitted_ranges(2, 30.0) == [(0, 4)]
    assert index.permitted_count(2, 30.0) == 4


def test_the_predicate_and_the_count_agree_under_linear():
    """Where they agree, they must — otherwise the split changed behaviour."""
    index = index_of(linear_chunks(), LINEAR)
    count = index.permitted_count(2, 0.0)
    for position in range(len(index)):
        assert index.permits(position, 2, 0.0) == (position < count)


def test_a_prefix_comparison_would_admit_an_unplayed_episode():
    """**The test the plan says a prefix comparison passes wrongly — which is why it exists.**

    A permitted set with a hole in it (episodes 1 and 3, not 2) is what a listener who skipped an
    episode has. `permitted_count` is 4, so `position < 4` admits positions 2 and 3 — the whole of
    episode 2, which they never played. `permits()` refuses them. The difference between the two is
    a silent spoiler leak.
    """
    chunks = episode_chunks()
    index = index_of(chunks, EPISODIC)
    # Construct the set case directly: today's single-bound API cannot express it, but the range
    # machinery can, and the predicate must be right the day the API can.
    index.permitted_ranges = lambda *_args, **_kwargs: [(0, 2), (4, 6)]

    assert index.permitted_count() == 4
    admitted_by_prefix = [p for p in range(6) if p < index.permitted_count()]
    admitted_by_predicate = [p for p in range(6) if index.permits(p)]

    assert admitted_by_prefix == [0, 1, 2, 3]
    assert admitted_by_predicate == [0, 1, 4, 5]
    assert 2 in admitted_by_prefix and 2 not in admitted_by_predicate, (
        "position 2 is episode 2, which this listener never played"
    )


def test_the_postcondition_rejects_an_episodic_leak():
    """The same hole, through the guard that actually ships."""
    index = index_of(episode_chunks(), EPISODIC)
    index.permitted_ranges = lambda *_args, **_kwargs: [(0, 2), (4, 6)]

    permitted = [{"position": 0}, {"position": 5}]
    assert_within_permitted_region(index, permitted)  # must not raise

    with pytest.raises(SpoilerLeak, match="outside the permitted region"):
        assert_within_permitted_region(index, [{"position": 0}, {"position": 2}])


def test_a_multi_range_region_builds_an_or_selector():
    """`IDSelectorOr` is what keeps a set exact and *inside the scan*. A metadata post-filter would
    search first and discard after, returning fewer than top_k whenever forbidden chunks outrank
    permitted ones."""
    import faiss

    index = index_of(episode_chunks(), EPISODIC)
    index.permitted_ranges = lambda *_args, **_kwargs: [(0, 2), (4, 6)]

    selector = index.permitted_selector()
    assert isinstance(selector, faiss.IDSelectorOr)


def test_a_search_over_a_split_region_returns_only_permitted_positions():
    """The property the selector exists for, asserted through a real search."""
    chunks = episode_chunks()
    index = index_of(chunks, EPISODIC)
    index.permitted_ranges = lambda *_args, **_kwargs: [(0, 2), (4, 6)]

    query = np.zeros(8, dtype="float32")
    query[0] = 1.0
    hits = index.search(query, top_k=6)

    assert {hit.position for hit in hits} <= {0, 1, 4, 5}
    assert all(index.permits(hit.position) for hit in hits)


# --------------------------------------------------------------- none: nothing to spoil


def test_none_mode_applies_no_filter():
    """A standalone talk has no progress to respect."""
    index = index_of(linear_chunks(), NONE)
    assert index.permitted_count(1, 10.0) == len(index)
    assert index.permitted_selector(1, 10.0) is None
    assert all(index.permits(p, 1, 10.0) for p in range(len(index)))


# --------------------------------------------------------------- the mode is a property of the index


def test_the_mode_round_trips_through_the_sidecar(tmp_path):
    index = index_of(episode_chunks(), EPISODIC)
    save_index(index, tmp_path / "podcast")
    assert load_index(tmp_path / "podcast").progress_mode == EPISODIC


def test_a_sidecar_without_a_mode_loads_as_linear(tmp_path):
    """Every index written before this phase is linear by definition, so the default is what keeps
    them loading unchanged."""
    import json

    index = index_of(linear_chunks(), LINEAR)
    save_index(index, tmp_path / "old")
    payload = json.loads((tmp_path / "old" / "metadata.json").read_text())
    del payload["progress_mode"]
    (tmp_path / "old" / "metadata.json").write_text(json.dumps(payload))

    assert load_index(tmp_path / "old").progress_mode == LINEAR


def test_the_mode_is_not_a_search_argument():
    """Layer 3 stays pure: no caller passes policy, just as no caller passes a cutoff. A mode
    supplied per query would reinterpret timestamps the index already holds."""
    import inspect

    for name in ("search", "permitted_ranges", "permitted_count", "permits", "permitted_selector"):
        params = inspect.signature(getattr(ContentIndex, name)).parameters
        assert "progress_mode" not in params, f"{name} must not accept a mode"
