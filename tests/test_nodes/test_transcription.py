import shutil
import subprocess

import pytest

from app.nodes.chunking.chapter_detect import (
    BookPart,
    assemble_book,
    chapter_from_filename,
    detect_chapters,
    part_duration,
)
from app.nodes.transcription.transcribe import TranscribedSegment, Transcript, WhisperTranscriber
from app.nodes.transcription.validate import assess, repeated_phrases
from app.services.faiss_service import assert_retrieval_order

REFERENCE = (
    "The lighthouse at Kessel Point had stood for ninety years before anyone thought to name it. "
    "The keeper's name was Elias Thorn, and he had served the light for thirty-one years."
)


def segment(text, start, end, logprob=-0.2, no_speech=0.01, compression=1.4):
    return TranscribedSegment(
        text=text,
        start=start,
        end=end,
        avg_logprob=logprob,
        no_speech_prob=no_speech,
        compression_ratio=compression,
    )


def transcript(*segments, duration=None, model="test"):
    end = duration if duration is not None else (segments[-1].end if segments else 0.0)
    return Transcript(segments=tuple(segments), model=model, duration=end)


def test_transcript_text_joins_and_strips():
    t = transcript(segment("  first. ", 0, 2), segment("second.", 2, 4))
    assert t.text == "first. second."


def test_transcript_text_skips_blank_segments():
    assert transcript(segment("kept", 0, 1), segment("   ", 1, 2)).text == "kept"


def test_to_segments_produces_chunker_input():
    segments = transcript(segment("the keeper", 0.0, 4.0)).to_segments(chapter_id=3)
    assert segments[0].text == "the keeper"
    assert segments[0].chapter_id == 3
    assert (segments[0].start, segments[0].end) == (0.0, 4.0)


def test_to_segments_applies_a_time_offset():
    """Multi-file books restart timestamps at zero; the index requires book-absolute time."""
    segments = transcript(segment("later chapter", 0.0, 5.0)).to_segments(2, time_offset=100.0)
    assert (segments[0].start, segments[0].end) == (100.0, 105.0)


def test_to_segments_drops_empty_text():
    assert transcript(segment("  ", 0.0, 1.0)).to_segments() == []


def test_batching_is_off_by_default():
    """Batched decoding measured 2.6x faster but produced 26s segments against 4s, so a citation
    can start playback well before the line. Precision is the default; speed is opt-in."""
    assert WhisperTranscriber().batch_size == 0


def test_batch_size_is_reflected_in_the_recorded_model_name():
    """The transcript records which mode produced it, because segment granularity differs and a
    book ingested either way is not interchangeable."""
    assert WhisperTranscriber(model_size="base", batch_size=0).transcript_model == (
        "faster-whisper-base"
    )
    assert WhisperTranscriber(model_size="base", batch_size=8).transcript_model == (
        "faster-whisper-base-batched8"
    )


def test_batched_decoding_without_vad_is_rejected_at_construction():
    """The batched pipeline takes its clip timestamps from VAD and raises on anything longer than
    30s without them. Both are documented knobs, so the pairing must fail before an ingestion
    starts rather than hours into one."""
    with pytest.raises(ValueError, match="requires the VAD filter"):
        WhisperTranscriber(batch_size=8, vad_filter=False)


def test_sequential_decoding_without_vad_is_allowed():
    """Only the batched path depends on VAD; turning it off sequentially is a supported trade."""
    assert WhisperTranscriber(batch_size=0, vad_filter=False).batch_size == 0


def test_transcriber_does_not_load_the_model_on_construction():
    """Constructing must be free — the graph builds transcribers it may never use."""
    assert WhisperTranscriber()._model is None


def test_transcriber_rejects_a_missing_file():
    with pytest.raises(FileNotFoundError):
        WhisperTranscriber().transcribe("/nonexistent/audio.mp3")


def test_repeated_phrases_detects_a_decoding_loop():
    looped = "and then he said " * 5
    assert repeated_phrases(looped, size=4, threshold=3)


def test_repeated_phrases_ignores_normal_prose():
    assert repeated_phrases(REFERENCE, size=5, threshold=3) == ()


def test_repeated_phrases_ignores_a_formula_recurring_at_intervals():
    """Measured against a LibriVox Odyssey: the Homeric formula "tell me, and tell me true"
    recurs three times and tripped a frequency-only check. Epic verse, liturgy and choruses all
    repeat deliberately, so distance between occurrences is what separates style from a stuck
    decode."""
    formula = "tell me and tell me true who you are"
    # Filler must itself be non-repetitive, or it trips the very check under test.
    gap = " ".join(f"w{i}" for i in range(60))
    text = f"{formula} {gap} {formula} {gap} {formula}"
    assert repeated_phrases(text, size=5, threshold=3) == ()


def test_repeated_phrases_still_catches_a_loop_inside_formulaic_text():
    formula = "tell me and tell me true who you are"
    gap = " ".join(f"w{i}" for i in range(60))
    looped = " ".join([formula] * 4)
    assert repeated_phrases(f"{formula} {gap} {looped}", size=5, threshold=3)


def test_repeated_phrases_catches_a_loop_whose_period_exceeds_the_ngram():
    """A stuck decoder loops on a whole clause, not on five words, so the repeat period is the
    length of the clause. Totalling every small gap in the transcript missed this shape entirely:
    380 words of nothing but one repeated clause scored as clean."""
    clause = "and then he said to me that it was the very same thing he had told her before now"
    assert repeated_phrases(" ".join([clause] * 20), size=5, threshold=3)


def test_repeated_phrases_ignores_a_refrain_doubled_at_intervals():
    """A chorus sung twice through is deliberate. Totalling nearby repeats let three such pairs
    add up to a loop, so only a run of consecutive close repeats counts."""
    refrain = "sing we now of joy and gladness"
    gap = " ".join(f"w{i}" for i in range(60))
    assert repeated_phrases(f"{refrain} {refrain} {gap} " * 3, size=5, threshold=3) == ()


def test_repeated_phrases_handles_text_shorter_than_the_window():
    assert repeated_phrases("two words", size=5, threshold=2) == ()


def test_clean_transcript_passes_the_gate():
    report = assess(transcript(segment("the keeper trimmed the wick", 0.0, 4.0)))
    assert report.passed
    assert report.problems == ()


def test_empty_transcript_fails():
    report = assess(transcript())
    assert not report.passed
    assert "empty" in report.problems[0]


def test_low_confidence_fails():
    report = assess(transcript(segment("mumbled words", 0.0, 4.0, logprob=-2.5)))
    assert not report.passed
    assert any("confidence" in p for p in report.problems)


def test_non_speech_fails():
    report = assess(transcript(segment("music playing", 0.0, 4.0, no_speech=0.95)))
    assert not report.passed
    assert any("non-speech" in p for p in report.problems)


def test_high_compression_ratio_fails():
    """Whisper's own published threshold for a failed decode, reused rather than invented."""
    report = assess(transcript(segment("looping text", 0.0, 4.0, compression=3.0)))
    assert not report.passed
    assert any("repetition loop" in p for p in report.problems)


def test_repetition_is_reported_with_the_offending_phrase():
    looped = "and then he said and then he said and then he said and then he said"
    report = assess(transcript(segment(looped, 0.0, 10.0)))
    assert not report.passed
    assert report.repeated_phrases


def test_chapter_from_filename_variants():
    assert chapter_from_filename("01-chapter.mp3") == 1
    assert chapter_from_filename("chapter_12.m4a") == 12
    assert chapter_from_filename("part 3.wav") == 3
    assert chapter_from_filename("intro.mp3") is None


def test_chapter_from_filename_prefers_the_last_number():
    """Otherwise a year or bitrate in the name wins over the chapter."""
    assert chapter_from_filename("audiobook_2024_ch07.mp3") == 7


def test_detect_chapters_orders_by_filename_number():
    assert detect_chapters(["03-c.mp3", "01-a.mp3", "02-b.mp3"]) == [3, 1, 2]


def test_detect_chapters_falls_back_to_position_when_names_are_unnumbered():
    assert detect_chapters(["intro.mp3", "middle.mp3", "end.mp3"]) == [1, 2, 3]


def test_detect_chapters_falls_back_when_numbering_is_partial():
    """A partial numbering is worse than none — it would silently reorder the book."""
    assert detect_chapters(["01-a.mp3", "b.mp3"]) == [1, 2]


def test_detect_chapters_falls_back_on_duplicate_numbers():
    assert detect_chapters(["01-a.mp3", "01-b.mp3"]) == [1, 2]


def test_detect_chapters_on_no_files():
    assert detect_chapters([]) == []


def test_assemble_book_makes_timestamps_book_absolute():
    first = transcript(segment("chapter one", 0.0, 40.0), duration=40.0)
    second = transcript(segment("chapter two", 0.0, 30.0), duration=30.0)
    segments = assemble_book(
        [BookPart("b.mp3", second, 2), BookPart("a.mp3", first, 1)]
    )

    assert [s.chapter_id for s in segments] == [1, 2]
    assert segments[0].start == 0.0
    assert segments[1].start == 40.0, "chapter two must be shifted past chapter one"


def test_assembled_book_satisfies_the_index_invariant():
    """The real requirement: faiss_service rejects non-advancing timestamps, and per-file
    numbering starting at zero is exactly what it guards against."""
    parts = [
        BookPart(f"{i:02d}.mp3", transcript(segment(f"chapter {i}", 0.0, 20.0), duration=20.0), i)
        for i in (1, 2, 3)
    ]
    segments = assemble_book(parts)
    from app.nodes.chunking.chunk import Chunk

    chunks = [
        Chunk(s.text, s.chapter_id, s.start, s.end, 5, i) for i, s in enumerate(segments)
    ]
    assert_retrieval_order(chunks)


def test_part_duration_prefers_the_transcribed_span():
    """VAD trimming can leave the reported duration longer than what was transcribed;
    overshooting would open a silent gap in the timeline."""
    assert part_duration(transcript(segment("x", 0.0, 55.0), duration=50.0)) == 55.0
    assert part_duration(transcript(segment("x", 0.0, 45.0), duration=50.0)) == 50.0


def test_part_duration_of_an_empty_transcript():
    assert part_duration(Transcript(segments=(), model="t", duration=12.0)) == 12.0


@pytest.mark.skipif(shutil.which("say") is None, reason="requires macOS `say`")
def test_transcribes_real_audio_with_known_ground_truth(tmp_path):
    """End-to-end against synthesised speech, which gives an exact reference transcript and so a
    real WER — the one situation where WER is computable without a labelled corpus.

    TTS audio is unrealistically clean, so this proves the plumbing and the timestamp handoff,
    not robustness on real narration.
    """
    audio = tmp_path / "reference.aiff"
    subprocess.run(["say", "-o", str(audio), REFERENCE], check=True)

    result = WhisperTranscriber().transcribe(audio)
    assert result.segments
    assert result.duration > 0
    assert "kessel" in result.text.lower()
    assert "elias thorn" in result.text.lower()

    assert assess(result).passed

    segments = result.to_segments(chapter_id=1)
    assert segments[0].start >= 0.0
    assert all(a.end <= b.end for a, b in zip(segments, segments[1:]))


def test_progress_is_reported_per_file(tmp_path, monkeypatch):
    """One update for a whole batch leaves the caller unable to tell progress from a hang — five
    files of an audiobook is over twenty minutes with no sign of life."""
    from app.services import ingestion

    files = []
    for index in (1, 2, 3):
        path = tmp_path / f"{index:02d}-chapter.wav"
        path.write_bytes(b"fake")
        files.append(path)

    class FakeTranscriber:
        def transcribe(self, path):
            return transcript(segment("some words here", 0.0, 60.0), duration=60.0)

    class FakeEmbedder:
        model_name = "fake"

        @property
        def tokenizer(self):
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

        def encode_chunks(self, chunks):
            import numpy as np

            vectors = np.random.default_rng(0).standard_normal((len(chunks), 8)).astype("float32")
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors

    class FakeStore:
        def upsert_book(self, **kwargs):
            return None

    seen = []
    ingestion.ingest_book(
        audio_paths=files,
        book_id="b",
        title="T",
        embedder=FakeEmbedder(),
        transcriber=FakeTranscriber(),
        metadata=FakeStore(),
        index_dir=tmp_path / "index",
        on_stage=lambda stage, detail: seen.append((stage, detail)),
    )

    transcribing = [detail for stage, detail in seen if stage == "transcribing"]
    # Completions rather than positions: files are transcribed concurrently, so they no longer
    # finish in the order they started and "file 2 of 3" would name whichever happened to land.
    assert any("1 of 3 files done" in d for d in transcribing)
    assert any("3 of 3 files done" in d for d in transcribing)
    assert any("min left" in d for d in transcribing), "should estimate remaining time"
    assert [stage for stage, _ in seen][-3:] == ["chunking", "embedding", "indexing"]


def test_concurrent_transcription_still_returns_the_book_in_order(tmp_path):
    """Files finish out of order under concurrency, and chapter ids drive the spoiler filter — a
    reordered book leaks content past the listener's progress with no error."""
    import time

    from app.services import ingestion

    # The first file is slowest, so completion order is the reverse of book order.
    delays = {"01-chapter.wav": 0.20, "02-chapter.wav": 0.10, "03-chapter.wav": 0.01}
    files = []
    for name in sorted(delays):
        path = tmp_path / name
        path.write_bytes(b"fake")
        files.append(path)

    class SlowTranscriber:
        def transcribe(self, path):
            time.sleep(delays[path.name])
            return transcript(segment(f"text of {path.name}", 0.0, 60.0), duration=60.0)

    parts, _ = ingestion._transcribe_all(
        files, [1, 2, 3], SlowTranscriber(), lambda stage, detail: None
    )

    assert [p.chapter_id for p in parts] == [1, 2, 3]
    assert [p.path.name for p in parts] == sorted(delays)
    assert "01-chapter" in parts[0].transcript.text


def test_remaining_estimate_extrapolates_from_completed_files():
    from app.services.ingestion import _estimate_remaining

    assert _estimate_remaining(1, 5, 60) == 240.0
    assert _estimate_remaining(4, 5, 240) == 60.0
    assert _estimate_remaining(5, 5, 300) == 0.0
    assert _estimate_remaining(0, 5, 0) == 0.0
