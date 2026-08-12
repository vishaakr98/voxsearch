import json

import numpy as np
import pytest

from app.nodes.chunking.chunk import Chunk
from app.services.faiss_service import (
    METADATA_FILENAME,
    SpoilerLeak,
    assert_retrieval_order,
    assert_within_permitted_region,
    build_index,
    load_index,
    save_index,
)


def synthetic(chapters_and_times, dimension=8, seed=0):
    chunks = [
        Chunk(
            text=f"chapter {chapter} at {start}",
            chapter_id=chapter,
            start_time=float(start),
            end_time=float(start) + 1.0,
            token_count=5,
            chunk_index=position,
        )
        for position, (chapter, start) in enumerate(chapters_and_times)
    ]
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((len(chunks), dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return chunks, vectors


def test_build_rejects_length_mismatch():
    chunks, vectors = synthetic([(1, 0), (1, 5)])
    with pytest.raises(ValueError, match="chunks but"):
        build_index(chunks, vectors[:1], "test")


def test_order_check_rejects_decreasing_chapter():
    chunks, _ = synthetic([(1, 0), (2, 5), (1, 10)])
    with pytest.raises(ValueError, match="chapter_id decreases"):
        assert_retrieval_order(chunks)


def test_order_check_rejects_decreasing_time():
    chunks, _ = synthetic([(1, 0), (1, 20), (2, 5)])
    with pytest.raises(ValueError, match="start_time does not advance"):
        assert_retrieval_order(chunks)


def test_order_check_allows_equal_times_inside_a_chapter():
    chunks, _ = synthetic([(1, 10), (1, 10), (1, 25)])
    assert_retrieval_order(chunks)


def test_order_check_message_names_the_per_file_timestamp_trap():
    chunks, _ = synthetic([(1, 0), (2, 0)])
    with pytest.raises(ValueError, match="content-absolute"):
        assert_retrieval_order(chunks)


def test_build_rejects_unordered_chunks():
    chunks, vectors = synthetic([(2, 0), (1, 5)])
    with pytest.raises(ValueError):
        build_index(chunks, vectors, "test")


def test_cutoff_without_filters_is_everything():
    chunks, vectors = synthetic([(1, 0), (1, 5), (2, 10)])
    index = build_index(chunks, vectors, "test")
    assert index.permitted_cutoff() == 3


def test_cutoff_by_chapter():
    chunks, vectors = synthetic([(1, 0), (1, 5), (2, 10), (3, 20)])
    index = build_index(chunks, vectors, "test")
    assert index.permitted_cutoff(until_chapter=1) == 2
    assert index.permitted_cutoff(until_chapter=2) == 3
    assert index.permitted_cutoff(until_chapter=99) == 4


def test_cutoff_by_time():
    chunks, vectors = synthetic([(1, 10), (1, 20), (2, 30)])
    index = build_index(chunks, vectors, "test")
    assert index.permitted_cutoff(until_time_seconds=25) == 2
    assert index.permitted_cutoff(until_time_seconds=5) == 0


def test_cutoff_combines_filters_by_taking_the_stricter():
    chunks, vectors = synthetic([(1, 10), (1, 20), (2, 30), (3, 40)])
    index = build_index(chunks, vectors, "test")
    assert index.permitted_cutoff(until_chapter=3, until_time_seconds=25) == 2
    assert index.permitted_cutoff(until_chapter=1, until_time_seconds=999) == 2


# ------------------------------------------------------------------- the answer-side postcondition


def test_permits_agrees_with_the_cutoff_at_every_position():
    """`permits` exists so callers stop open-coding `position < cutoff`. While permission is a
    prefix the two must agree exactly, or the postcondition is testing a different rule from the
    filter it is meant to be checking."""
    chunks, vectors = synthetic([(1, 0), (1, 5), (2, 10), (3, 20)])
    index = build_index(chunks, vectors, "test")

    for until_chapter in (0, 1, 2, 3, 99):
        cutoff = index.permitted_cutoff(until_chapter=until_chapter)
        for position in range(len(chunks)):
            assert index.permits(position, until_chapter=until_chapter) == (position < cutoff)


def test_permits_rejects_a_position_outside_the_index():
    chunks, vectors = synthetic([(1, 0), (1, 5)])
    index = build_index(chunks, vectors, "test")
    assert index.permits(-1) is False
    assert index.permits(99) is False


def test_the_postcondition_passes_for_permitted_chunks():
    chunks, vectors = synthetic([(1, 0), (1, 5), (2, 10), (3, 20)])
    index = build_index(chunks, vectors, "test")
    permitted = [{"position": 0}, {"position": 1}]
    assert_within_permitted_region(index, permitted, until_chapter=1)


def test_the_postcondition_raises_on_a_leaked_chunk():
    """The assertion that this guard actually fires.

    A gate that has never been observed to fail is not known to work — it may be checking an
    empty list, or a rule that is true by construction. Position 2 is chapter 2, so a listener
    who has only heard chapter 1 must not see it, and the error names the position and the cutoff
    because the first question on encountering this in a log is "how far out was it?".
    """
    chunks, vectors = synthetic([(1, 0), (1, 5), (2, 10), (3, 20)])
    index = build_index(chunks, vectors, "test")

    with pytest.raises(SpoilerLeak, match="positions \\[2\\]"):
        assert_within_permitted_region(
            index, [{"position": 0}, {"position": 2}], until_chapter=1
        )


def test_the_postcondition_is_vacuously_true_for_no_chunks():
    """The `no_content` branch and the empty-permitted-region case both arrive here with nothing,
    and must not be treated as a leak."""
    chunks, vectors = synthetic([(1, 0), (1, 5)])
    index = build_index(chunks, vectors, "test")
    assert_within_permitted_region(index, [], until_chapter=1)


def test_search_returns_nothing_when_nothing_is_permitted():
    chunks, vectors = synthetic([(1, 10), (1, 20)])
    index = build_index(chunks, vectors, "test")
    assert index.search(vectors[0], top_k=5, until_time_seconds=1) == []


def test_search_scores_are_descending(kessel_index, embedder):
    query = embedder.encode(["what happened to the ship?"])[0]
    hits = kessel_index.search(query, top_k=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_top_k(kessel_index, embedder):
    query = embedder.encode(["the lighthouse"])[0]
    assert len(kessel_index.search(query, top_k=3)) == 3


def test_search_rejects_wrong_dimension(kessel_index):
    with pytest.raises(ValueError, match="dimensions"):
        kessel_index.search(np.zeros(16, dtype=np.float32), top_k=3)


def test_retrieves_the_answer_it_should(kessel_index, embedder):
    query = embedder.encode(["how many years did Elias Thorn serve at the lighthouse?"])[0]
    hits = kessel_index.search(query, top_k=3)
    assert any("thirty-one years" in h.chunk.text for h in hits)


def test_spoiler_filter_hides_later_chapters(kessel_index, embedder):
    query = embedder.encode(["what happened to the Marianne?"])[0]

    unrestricted = kessel_index.search(query, top_k=5)
    assert any(h.chunk.chapter_id == 2 for h in unrestricted)

    restricted = kessel_index.search(query, top_k=5, until_chapter=1)
    assert restricted, "filtering should still return chapter 1 chunks"
    assert all(h.chunk.chapter_id == 1 for h in restricted)
    assert not any("Marianne" in h.chunk.text for h in restricted)


def test_spoiler_filter_hides_later_timestamps(kessel_index, embedder):
    query = embedder.encode(["why did the keeper leave?"])[0]
    hits = kessel_index.search(query, top_k=5, until_time_seconds=100.0)
    assert hits
    assert all(h.chunk.start_time <= 100.0 for h in hits)


def test_filtered_search_returns_full_top_k_when_possible(kessel_index, embedder):
    query = embedder.encode(["the keeper and the light"])[0]
    cutoff = kessel_index.permitted_cutoff(until_chapter=1)
    hits = kessel_index.search(query, top_k=3, until_chapter=1)
    assert cutoff >= 3
    assert len(hits) == 3


def test_save_and_load_round_trip(kessel_index, embedder, tmp_path):
    save_index(kessel_index, tmp_path)
    reloaded = load_index(tmp_path)

    assert len(reloaded) == len(kessel_index)
    assert reloaded.dimension == kessel_index.dimension
    assert reloaded.model_name == kessel_index.model_name

    query = embedder.encode(["what happened to the ship?"])[0]
    before = kessel_index.search(query, top_k=5, until_chapter=2)
    after = reloaded.search(query, top_k=5, until_chapter=2)
    assert [h.position for h in before] == [h.position for h in after]
    assert [h.chunk.text for h in before] == [h.chunk.text for h in after]


def test_load_detects_metadata_mismatch(kessel_index, tmp_path):
    save_index(kessel_index, tmp_path)
    payload = json.loads((tmp_path / METADATA_FILENAME).read_text())
    payload["chunks"] = payload["chunks"][:-1]
    (tmp_path / METADATA_FILENAME).write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="vectors but metadata"):
        load_index(tmp_path)


def test_stats_reports_the_index(kessel_index):
    stats = kessel_index.stats()
    assert stats["vectors"] == len(kessel_index)
    assert stats["dimension"] == 384
    assert stats["chapters"] == [1, 2, 3]
    assert stats["duration_seconds"] > 0
