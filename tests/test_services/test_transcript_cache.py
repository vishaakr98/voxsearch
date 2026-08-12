"""The transcript cache, and the key that decides when it is allowed to answer.

A cache miss costs one decode. A false hit indexes the wrong audio under the right name, and every
downstream guarantee — chapter ids, timestamps, the spoiler filter — is computed from a transcript,
so it would be wrong silently and in a way no later check could catch. That asymmetry is why most
of this file is about *refusing* to answer rather than about answering.

`_transcribe_all` is exercised here with a fake transcriber rather than Whisper: the point is which
files get decoded, and a real decode would make the suite take minutes.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.nodes.transcription.transcribe import TranscribedSegment, Transcript
from app.services import transcript_cache
from app.services.ingestion import _transcribe_all


def transcript(text: str = "the keeper trimmed the wick", duration: float = 12.0) -> Transcript:
    return Transcript(
        segments=(
            TranscribedSegment(text=text, start=0.0, end=duration, avg_logprob=-0.2,
                               no_speech_prob=0.01),
        ),
        model="faster-whisper-base",
        language="en",
        duration=duration,
    )


@dataclass
class FakeTranscriber:
    """Counts decodes, which is the only thing these tests actually measure."""

    transcript_model: str = "faster-whisper-base"
    batch_size: int = 0

    def __post_init__(self):
        self.decoded: list[str] = []

    def transcribe(self, path: Path) -> Transcript:
        self.decoded.append(path.name)
        return transcript(f"decoded {path.name}")


@pytest.fixture
def audio(tmp_path) -> Path:
    path = tmp_path / "ch01.mp3"
    path.write_bytes(b"not really audio")
    return path


# ------------------------------------------------------------------ round trip


def test_a_stored_transcript_comes_back_intact(tmp_path, audio):
    original = transcript()
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", original)
    loaded = transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base")

    assert loaded == original, "the cache must be lossless; downstream reads every field"


def test_the_confidence_signals_survive(tmp_path, audio):
    """The quality gate reads avg_logprob and no_speech_prob. A cache that dropped them would
    silently pass every gate it was asked about."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    loaded = transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base")

    assert loaded.segments[0].avg_logprob == -0.2
    assert loaded.segments[0].no_speech_prob == 0.01


def test_a_missing_entry_is_simply_a_miss(tmp_path, audio):
    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is None


# ------------------------------------------------------------------ the key


def test_a_different_decoding_mode_misses(tmp_path, audio):
    """The point of putting the model in the key.

    Batched decoding produces coarser segments — a citation can land ~26s before the line it
    quotes rather than ~4s — so a book ingested `fast=true` is not interchangeable with the same
    book ingested precisely. Serving one for the other would move every timestamp in the index.
    """
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())

    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base-batched8") is None
    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is not None


def test_a_replaced_file_misses(tmp_path, audio):
    """A re-upload under the same name is exactly what size and mtime are in the key for."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is not None

    audio.write_bytes(b"a different recording entirely")

    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is None


def test_another_book_does_not_share_the_entry(tmp_path, audio):
    """Two books can both hold a `ch01.mp3`."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    assert transcript_cache.load(tmp_path, "odyssey", audio, "faster-whisper-base") is None


def test_a_stale_format_version_misses(tmp_path, audio):
    """Deserialising an older layout into today's fields would be worse than no cache."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    entry = next((tmp_path / "kessel").glob("*.json"))
    payload = json.loads(entry.read_text())
    payload["format"] = transcript_cache.FORMAT + 1
    entry.write_text(json.dumps(payload))

    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is None


# ------------------------------------------------------------------ never raises


def test_a_corrupt_entry_is_a_miss_not_a_crash(tmp_path, audio):
    """The process this exists to survive is one that died mid-write."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    entry = next((tmp_path / "kessel").glob("*.json"))
    entry.write_text('{"format": 1, "source": {"name": "ch01.mp3"')  # truncated

    assert transcript_cache.load(tmp_path, "kessel", audio, "faster-whisper-base") is None


def test_a_partial_write_is_never_visible(tmp_path, audio):
    """Written to a temporary name and renamed, so a reader never sees half a file."""
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())
    assert list((tmp_path / "kessel").glob("*.partial")) == []


def test_an_unwritable_cache_does_not_fail_the_ingestion(tmp_path, audio, monkeypatch):
    """The transcript is already in hand; failing to cache it costs the next run a decode."""
    def explode(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(Path, "mkdir", explode)
    transcript_cache.store(tmp_path, "kessel", audio, "faster-whisper-base", transcript())


# ------------------------------------------------------------------ through _transcribe_all


def test_the_second_run_decodes_nothing(tmp_path):
    """The headline win: re-running an ingestion does not re-transcribe.

    This is what makes `/process-audio/{book_id}` do what its docstring claims — re-chunk and
    re-embed without re-transcribing — and what turns a retry after a failed file from two hours
    back into seconds.
    """
    paths = []
    for n in (1, 2, 3):
        path = tmp_path / f"ch{n:02d}.mp3"
        path.write_bytes(f"audio {n}".encode())
        paths.append(path)
    cache = tmp_path / "cache"

    first = FakeTranscriber()
    _transcribe_all(paths, [1, 2, 3], first, lambda *a: None, book_id="kessel", cache_dir=cache)
    assert sorted(first.decoded) == ["ch01.mp3", "ch02.mp3", "ch03.mp3"]

    second = FakeTranscriber()
    parts, _ = _transcribe_all(
        paths, [1, 2, 3], second, lambda *a: None, book_id="kessel", cache_dir=cache
    )

    assert second.decoded == [], "every file should have come from the cache"
    assert [part.chapter_id for part in parts] == [1, 2, 3]
    assert parts[0].transcript.text == "decoded ch01.mp3", "and with the right transcript"


def test_only_the_files_that_failed_are_decoded_again(tmp_path):
    """The case the cache exists for: a job that dies partway.

    One failed file still fails the whole ingestion — that is defect #3 and the ingestion graph is
    what fixes it. But the retry is now cheap, because the files that already succeeded are on
    disk. This is the resumability win without the graph.
    """
    paths = []
    for n in (1, 2, 3):
        path = tmp_path / f"ch{n:02d}.mp3"
        path.write_bytes(f"audio {n}".encode())
        paths.append(path)
    cache = tmp_path / "cache"

    class FailsOnTheLast(FakeTranscriber):
        def transcribe(self, path: Path) -> Transcript:
            if path.name == "ch03.mp3":
                raise RuntimeError("decode failed")
            return super().transcribe(path)

    with pytest.raises(RuntimeError):
        _transcribe_all(
            paths, [1, 2, 3], FailsOnTheLast(), lambda *a: None,
            book_id="kessel", cache_dir=cache,
        )

    retry = FakeTranscriber()
    _transcribe_all(paths, [1, 2, 3], retry, lambda *a: None, book_id="kessel", cache_dir=cache)

    assert retry.decoded == ["ch03.mp3"], (
        "the retry must re-decode only the file that failed, not the two that succeeded"
    )


def test_the_cache_can_be_switched_off(tmp_path, audio):
    """`cache_dir=None` leaves the old behaviour exactly as it was."""
    cache_free = FakeTranscriber()
    _transcribe_all([audio], [1], cache_free, lambda *a: None)
    _transcribe_all([audio], [1], cache_free, lambda *a: None)

    assert cache_free.decoded == ["ch01.mp3", "ch01.mp3"]
    assert not (tmp_path / "cache").exists()


def test_ingest_book_caches_where_it_is_told(tmp_path, embedder):
    """The directory is a parameter beside index_dir, not a read of the global settings.

    Otherwise the suite caches into the repo's own `data/`, and a test's transcripts outlive the
    test — which is both a stray-file problem and a way for one test to serve another's audio.
    """
    from app.services import ingestion

    files = []
    for n in (1, 2):
        path = tmp_path / f"{n:02d}-chapter.wav"
        path.write_bytes(f"audio {n}".encode())
        files.append(path)

    class FakeStore:
        def upsert_book(self, **kwargs):
            return None

    transcripts = tmp_path / "transcripts"
    ingestion.ingest_book(
        audio_paths=files,
        book_id="kessel",
        title="T",
        embedder=embedder,
        transcriber=FakeTranscriber(),
        metadata=FakeStore(),
        index_dir=tmp_path / "index",
        transcript_dir=transcripts,
    )

    assert sorted(p.name for p in (transcripts / "kessel").glob("*.json")) == [
        "01-chapter.wav.faster-whisper-base.json",
        "02-chapter.wav.faster-whisper-base.json",
    ]
    assert not (Path("data") / "transcripts").exists(), "must not write into the repo"
