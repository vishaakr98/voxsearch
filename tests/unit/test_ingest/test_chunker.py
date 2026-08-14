import pytest

from app.ingest.chunker import Chunker
from app.schemas import Segment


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


RUNON = (
    "Tell me, O Muse, of that ingenious hero who travelled far and wide after he had sacked "
    "the famous town of Troy, and many cities did he visit whose manners and customs he learned, "
    "and many were the sufferings extraordinarily encountered by unquestionably indefatigable "
    "Odysseus upon the incomprehensibly tempestuous sea while seeking to preserve his own life "
    "and bring his men safely home, "
) * 6


def test_long_sentence_never_exceeds_the_budget(tokenizer):
    """Regression. Cutting a run-on sentence at an arbitrary token boundary orphaned a word
    fragment, and WordPiece is word-local — "tempestuous" is `tempest ##uous` in place, but a
    leftover "uous" is not one token. A 254-token budget produced 255, tripping the embedder's
    256-token assertion and failing an ingestion at chunk 148.
    """
    chunker = Chunker(tokenizer, size_tokens=254, overlap_tokens=50)
    chunks = chunker.chunk([Segment(text=RUNON, start=0.0, end=300.0)])

    assert len(chunks) > 1, "the sentence must actually be split for this to test anything"
    for chunk in chunks:
        actual = len(tokenizer.encode(chunk.text, add_special_tokens=False))
        assert actual <= 254, f"{actual} tokens in {chunk.text[:60]!r}"


def test_reported_token_count_matches_the_stored_text(tokenizer):
    """A count that disagrees with the text would mislead every downstream budget calculation."""
    chunker = Chunker(tokenizer, size_tokens=254, overlap_tokens=50)
    for chunk in chunker.chunk([Segment(text=RUNON, start=0.0, end=300.0)]):
        assert chunk.token_count == len(tokenizer.encode(chunk.text, add_special_tokens=False))


def test_splits_land_between_words(tokenizer):
    """The property that makes token counts additive: every boundary falls between words, so no
    chunk begins or ends with a word fragment."""
    chunker = Chunker(tokenizer, size_tokens=254, overlap_tokens=50)
    chunks = chunker.chunk([Segment(text=RUNON, start=0.0, end=300.0)])

    whole_words = set(RUNON.replace(",", " ").split())
    for chunk in chunks:
        first, last = chunk.text.split()[0], chunk.text.split()[-1]
        assert first.strip(",.") in {w.strip(",.") for w in whole_words}, f"starts mid-word: {first!r}"
        assert last.strip(",.") in {w.strip(",.") for w in whole_words}, f"ends mid-word: {last!r}"


def test_a_single_word_longer_than_the_budget_still_terminates(tokenizer):
    """No word boundary exists to cut at, so the loop must fall back to a token boundary rather
    than spin.

    The fixture has to stay under 100 characters per word: WordPiece collapses anything longer to
    a single `[UNK]`, so a longer one prices at one token and never reaches the path under test.
    """
    oversized = "abcdefghij" * 9
    assert len(tokenizer.encode(oversized, add_special_tokens=False)) > 8

    chunker = Chunker(tokenizer, size_tokens=8, overlap_tokens=0)
    chunks = chunker.chunk([Segment(text=oversized, start=0.0, end=5.0)])
    assert chunks
    for chunk in chunks:
        assert chunk.text
        assert len(tokenizer.encode(chunk.text, add_special_tokens=False)) <= 8


def test_an_oversized_word_is_trimmed_rather_than_dropped(tokenizer):
    """Popping the last word until the text fits used to empty the list for a single oversized
    word, and the caller skips an empty body — so the text left the book with nothing logged.
    Cutting inside the word keeps it, and the budget still holds."""
    chunker = Chunker(tokenizer, size_tokens=8, overlap_tokens=0)
    kept = chunker._fit_budget("abcdefghij" * 9)

    assert kept
    assert len(tokenizer.encode(kept, add_special_tokens=False)) <= 8


def test_budget_is_enforced_against_size_not_the_tokenizer_maximum(tokenizer):
    """`model_max_length` reports 512 for this tokenizer while the embedding model accepts 256 —
    the same distinction behind the original 512-vs-256 truncation bug. The chunker's contract is
    its own budget."""
    chunker = Chunker(tokenizer, size_tokens=64, overlap_tokens=0)
    assert tokenizer.model_max_length > 64
    for chunk in chunker.chunk([Segment(text=RUNON, start=0.0, end=300.0)]):
        assert len(tokenizer.encode(chunk.text, add_special_tokens=False)) <= 64
