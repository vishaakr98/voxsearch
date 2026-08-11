"""Edge semantics of the spoiler filter, pinned deliberately.

**This file pins incidentals on purpose.** Every assertion here describes what the code does
today at a boundary, not a requirement anyone wrote down first. Several are arguably arbitrary —
whether a chunk starting at exactly the cutoff second is included is a coin-flip decision that
`bisect_right` made for us. They are pinned precisely *because* they are arbitrary: a refactor
can change any of them without looking wrong, and the difference between "included" and
"excluded" at a boundary is the difference between a listener seeing a spoiler and not.

If one of these fails during the migration, the question to ask is not "how do I make it pass"
but "did I mean to change this, and is the new behaviour better?". Changing one is allowed. Doing
it without noticing is what this file exists to prevent.
"""

import numpy as np
import pytest

from app.nodes.chunking.chunk import Chunk
from app.nodes.generation.self_check import check_citations_exist
from app.services.faiss_service import build_index


def synthetic(chapters_and_times, duration=10.0, dimension=8, seed=0):
    """Chunks long enough to span a cutoff, which the shorter helper in test_faiss_service cannot."""
    chunks = [
        Chunk(
            text=f"chapter {chapter} at {start}",
            chapter_id=chapter,
            start_time=float(start),
            end_time=float(start) + duration,
            token_count=5,
            chunk_index=position,
        )
        for position, (chapter, start) in enumerate(chapters_and_times)
    ]
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((len(chunks), dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return build_index(chunks, vectors, "test"), vectors


# --------------------------------------------------------------------------- the cutoff itself


def test_a_chunk_starting_exactly_at_the_cutoff_is_included():
    """`bisect_right` semantics, and the inclusive side of the boundary.

    A listener paused at exactly 20.0s is treated as having heard the chunk that begins at 20.0s.
    Defensible — they pressed pause after it started — but it is a choice, and `bisect_left`
    would have made the opposite one with an identical-looking diff.
    """
    index, _ = synthetic([(1, 0), (1, 20), (2, 40)])
    assert index.permitted_cutoff(until_time_seconds=20.0) == 2
    assert index.permits(1, until_time_seconds=20.0) is True


def test_a_chunk_starting_just_after_the_cutoff_is_excluded():
    index, _ = synthetic([(1, 0), (1, 20), (2, 40)])
    assert index.permitted_cutoff(until_time_seconds=19.999) == 1
    assert index.permits(1, until_time_seconds=19.999) is False


def test_filtering_is_on_start_time_so_a_chunk_may_end_after_the_cutoff():
    """The listener hears part of a chunk and is shown all of it.

    Chunk 0 runs 0.0-10.0s. A listener at 5.0s has heard half of it, and the filter returns the
    whole thing — including the five seconds they have not reached. This is a real, if small,
    spoiler surface, and it is accepted deliberately: chunks are the unit of retrieval, and
    splitting one mid-sentence to honour a cutoff would produce a citation pointing at a fragment
    no timestamp can seek to.
    """
    index, _ = synthetic([(1, 0), (1, 20)], duration=10.0)
    assert index.permitted_cutoff(until_time_seconds=5.0) == 1
    assert index.chunks[0].end_time == 10.0


def test_zero_progress_means_no_filter_rather_than_no_access():
    """The sentinel that reads backwards.

    0 means "unfiltered", not "has heard nothing" — so a caller that forgets to send progress
    gets the whole recording rather than an empty result. Inherited from the specification and
    documented rather than changed; the failure mode of the opposite choice (silently answering
    nothing) is harder to notice than this one.
    """
    index, _ = synthetic([(1, 0), (1, 20), (2, 40)])
    assert index.permitted_cutoff(until_chapter=0, until_time_seconds=0.0) == 3


def test_the_two_filters_combine_by_taking_the_stricter():
    index, _ = synthetic([(1, 0), (1, 20), (2, 40), (3, 60)])
    assert index.permitted_cutoff(until_chapter=3, until_time_seconds=20.0) == 2
    assert index.permitted_cutoff(until_chapter=1, until_time_seconds=999.0) == 2


# ------------------------------------------------------------------------------ search clamping


def test_top_k_is_clamped_to_the_permitted_region():
    """Asking for more than the listener may see returns only what they may see.

    The clamp is what makes the filter free rather than merely correct: FAISS is asked for
    `min(top_k, cutoff)` inside the scan, so an early listener does not pay to retrieve and then
    discard results.
    """
    index, vectors = synthetic([(1, 0), (1, 20), (2, 40)])
    hits = index.search(vectors[0], top_k=10, until_time_seconds=20.0)
    assert [hit.position for hit in hits] == [0, 1]


def test_an_empty_permitted_region_returns_nothing_rather_than_everything():
    """The failure that would matter most if the guard were inverted."""
    index, vectors = synthetic([(1, 10), (1, 20)])
    assert index.permitted_cutoff(until_time_seconds=5.0) == 0
    assert index.search(vectors[0], top_k=5, until_time_seconds=5.0) == []


# ------------------------------------------------------------------------- citation bookkeeping


def test_an_invented_citation_is_reported_verbatim_and_unnormalised():
    """Deliberate: the marker is echoed exactly as the model wrote it.

    Rebuilding it from parsed numbers would turn nonsense like `[ch9 9:99]` into a tidy marker
    the model never produced, and the whole value of this check is telling a human what the model
    actually said.
    """
    shown = [{"chapter_id": 1, "start_time": 12.0}]
    assert check_citations_exist("Something. [ch9 9:99]", shown) == ["[ch9 9:99]"]


def test_citations_are_matched_by_the_minute_not_the_second():
    """A coarser match than the timestamps suggest, and the reason a valid citation passes.

    `check_citations_exist` buckets shown chunks as `(chapter_id, int(start_time) // 60)`, so any
    marker within the same minute of the same chapter is accepted. The model is asked to write
    `M:SS` from a chunk's start time, and rounding differences inside a minute would otherwise be
    reported as fabrications. It also means a marker can be wrong by up to 59 seconds and still
    pass — `check_spoilers`, not this function, is what bounds that.
    """
    shown = [{"chapter_id": 1, "start_time": 12.0}]
    assert check_citations_exist("A. [ch1 0:59]", shown) == []
    assert check_citations_exist("A. [ch1 1:00]", shown) == ["[ch1 1:00]"]


@pytest.mark.parametrize("answer", ["", "No citations at all.", "Not a marker: ch1 0:12"])
def test_an_answer_without_markers_reports_nothing(answer):
    assert check_citations_exist(answer, [{"chapter_id": 1, "start_time": 12.0}]) == []
