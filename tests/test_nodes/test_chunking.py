import pytest

from app.nodes.chunking.chunk import Chunker, Segment


@pytest.fixture
def chunker(tokenizer):
    return Chunker(tokenizer, size_tokens=64, overlap_tokens=13)


def test_rejects_overlap_larger_than_size(tokenizer):
    with pytest.raises(ValueError):
        Chunker(tokenizer, size_tokens=64, overlap_tokens=64)


def test_empty_input_yields_no_chunks(chunker):
    assert chunker.chunk([]) == []


def test_blank_segments_are_ignored(chunker):
    assert chunker.chunk([Segment(text="   ", start=0.0, end=1.0)]) == []


def test_chunk_indices_are_sequential(chunker, kessel_segments):
    chunks = chunker.chunk(kessel_segments)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_never_exceeds_token_budget(chunker, kessel_segments, tokenizer):
    for chunk in chunker.chunk(kessel_segments):
        actual = len(tokenizer.encode(chunk.text, add_special_tokens=False))
        assert actual <= chunker.size, f"{actual} tokens in {chunk.text[:60]!r}"


def test_chapters_are_never_merged(chunker, kessel_segments):
    chunks = chunker.chunk(kessel_segments)
    assert {c.chapter_id for c in chunks} == {1, 2, 3}
    for chunk in chunks:
        assert "The storm that took the Marianne" not in chunk.text or chunk.chapter_id == 2


def test_chapter_text_does_not_bleed_across_boundary(chunker, kessel_segments):
    chunks = chunker.chunk(kessel_segments)
    chapter_one = " ".join(c.text for c in chunks if c.chapter_id == 1)
    assert "Marianne" not in chapter_one
    assert "automated" not in chapter_one


def test_timestamps_are_ordered_and_within_chapter(chunker, kessel_segments):
    chunks = chunker.chunk(kessel_segments)
    for chapter_id in {c.chapter_id for c in chunks}:
        source = [s for s in kessel_segments if s.chapter_id == chapter_id]
        lo, hi = min(s.start for s in source), max(s.end for s in source)
        selected = [c for c in chunks if c.chapter_id == chapter_id]
        for chunk in selected:
            assert chunk.start_time < chunk.end_time
            assert lo <= chunk.start_time and chunk.end_time <= hi
        starts = [c.start_time for c in selected]
        assert starts == sorted(starts)


def test_consecutive_chunks_overlap_in_text(chunker, kessel_segments):
    chunks = [c for c in chunker.chunk(kessel_segments) if c.chapter_id == 1]
    assert len(chunks) >= 3
    for first, second in zip(chunks, chunks[1:]):
        tail = first.text.split()[-4:]
        assert any(word in second.text for word in tail)


def test_silence_gap_forces_a_boundary(tokenizer):
    segments = [
        Segment(text="He wound the clockwork and went down", start=0.0, end=4.0),
        Segment(text="Years later the engineers arrived", start=30.0, end=34.0),
    ]
    chunks = Chunker(tokenizer, size_tokens=256, overlap_tokens=0, silence_gap_seconds=1.0).chunk(
        segments
    )
    assert len(chunks) == 2


def test_overlap_smaller_than_one_sentence_still_overlaps(tokenizer, kessel_segments):
    chunks = Chunker(tokenizer, size_tokens=80, overlap_tokens=2).chunk(kessel_segments)
    chapter_one = [c for c in chunks if c.chapter_id == 1]
    assert len(chapter_one) >= 2
    first, second = chapter_one[0], chapter_one[1]
    assert first.text.split(".")[-2].strip()[:20] in second.text


def test_overlap_zero_produces_no_duplication(tokenizer, kessel_segments):
    chunks = Chunker(tokenizer, size_tokens=80, overlap_tokens=0).chunk(kessel_segments)
    sentences = [s.strip() for c in chunks for s in c.text.split(".") if s.strip()]
    assert len(sentences) == len(set(sentences))


def test_long_sentence_is_not_carried_back_as_overlap(tokenizer):
    long_sentence = "the sea kept moving against the black rock hour after hour " * 3
    segments = [
        Segment(text="A short opening line.", start=0.0, end=2.0),
        Segment(text=long_sentence.strip() + ".", start=2.0, end=20.0),
        Segment(text="Another short line follows.", start=20.0, end=22.0),
    ]
    chunks = Chunker(tokenizer, size_tokens=40, overlap_tokens=8).chunk(segments)
    assert not any(c.token_count > 40 for c in chunks)


def test_sentence_longer_than_budget_is_split(tokenizer):
    runon = "the sea kept moving and " * 40
    chunks = Chunker(tokenizer, size_tokens=32, overlap_tokens=0).chunk(
        [Segment(text=runon, start=0.0, end=60.0)]
    )
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(tokenizer.encode(chunk.text, add_special_tokens=False)) <= 32


def test_reassembled_chunks_cover_the_whole_transcript(tokenizer, kessel_segments):
    chunks = Chunker(tokenizer, size_tokens=64, overlap_tokens=0).chunk(kessel_segments)
    joined = " ".join(c.text for c in chunks)
    for segment in kessel_segments:
        head = " ".join(segment.text.split()[:3])
        assert head in joined
