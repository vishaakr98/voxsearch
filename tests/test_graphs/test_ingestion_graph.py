"""The ingestion graph: per-file isolation, and refusing to index a partial content.

Two properties carry this file. **One bad file must not destroy eleven good transcripts** — that
is defect #3, and it cost about two hours per occurrence. And **a partial ingestion must index
nothing**, because it is not a lesser success: `assemble_book` offsets each part by the cumulative
duration of the parts it was given, so a missing chapter shifts every later timestamp earlier,
`assert_retrieval_order` still passes, and the listener is quietly served content they have not
reached.

Whisper is never invoked. The fakes count decodes, which is the only thing worth measuring here.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from app.graphs.ingestion_graph import build_ingestion_graph, ingestion_config
from app.nodes.transcription.transcribe import TranscribedSegment, Transcript


def transcript(text: str, duration: float = 60.0) -> Transcript:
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
    transcript_model: str = "faster-whisper-base"
    batch_size: int = 0
    fail_on: tuple[str, ...] = ()

    def __post_init__(self):
        self.decoded: list[str] = []

    def transcribe(self, path: Path) -> Transcript:
        self.decoded.append(path.name)
        if path.name in self.fail_on:
            raise RuntimeError(f"decode failed for {path.name}")
        return transcript(f"the keeper trimmed the wick in {path.stem}")


class FakeStore:
    def __init__(self):
        self.upserted: list[dict] = []

    def upsert_content(self, **kwargs):
        self.upserted.append(kwargs)


@pytest.fixture
def audio(tmp_path):
    paths = []
    for n in (1, 2, 3):
        path = tmp_path / f"{n:02d}-chapter.wav"
        path.write_bytes(f"audio {n}".encode())
        paths.append(path)
    return paths


def initial(audio, tmp_path, **overrides) -> dict:
    base = {
        "content_id": "kessel",
        "title": "The Lighthouse",
        "author": "Fixture",
        "user_email": "reader@example.com",
        "audio_paths": [str(p) for p in audio],
        "index_dir": str(tmp_path / "index"),
        "transcript_dir": str(tmp_path / "transcripts"),
        "transcript_model": "faster-whisper-base",
        "transcribed": [],
        "failed_files": [],
        "warnings": [],
    }
    base.update(overrides)
    return base


@pytest.fixture
def graph(embedder):
    def build(transcriber, store=None, on_stage=None):
        return build_ingestion_graph(embedder, transcriber, store or FakeStore(), on_stage)

    return build


# ------------------------------------------------------------------ the happy path


def test_a_whole_book_is_transcribed_chunked_and_indexed(graph, audio, tmp_path):
    store = FakeStore()
    transcriber = FakeTranscriber()
    final = graph(transcriber, store).invoke(initial(audio, tmp_path), config=ingestion_config())

    assert sorted(transcriber.decoded) == ["01-chapter.wav", "02-chapter.wav", "03-chapter.wav"]
    assert final["chunk_count"] > 0
    assert final["chapter_count"] == 3
    assert not final.get("halted")
    assert len(store.upserted) == 1
    assert (tmp_path / "index" / "kessel").exists()


def test_the_fan_in_puts_the_book_back_in_chapter_order(graph, audio, tmp_path):
    """Branches finish out of order. `assemble_content` sorts internally so the timeline is safe
    either way, but `parts[0].transcript.model` and the warning order are not."""
    final = graph(FakeTranscriber()).invoke(initial(audio, tmp_path), config=ingestion_config())
    assert [part.chapter_id for part in final["parts"]] == [1, 2, 3]


# ------------------------------------------------------------------ defect #3: per-file isolation


def test_one_failed_file_does_not_raise(graph, audio, tmp_path):
    """The defect itself. `future.result()` re-raised, so a failure on file three destroyed the
    work already done on files one and two."""
    final = graph(FakeTranscriber(fail_on=("03-chapter.wav",))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )

    assert final["halted"] is True
    assert [Path(f["path"]).name for f in final["failed_files"]] == ["03-chapter.wav"]


def test_the_files_that_succeeded_are_still_transcribed(graph, audio, tmp_path):
    """The point of isolating the failure: the other two decodes completed and were cached."""
    final = graph(FakeTranscriber(fail_on=("03-chapter.wav",))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )

    assert sorted(Path(t["path"]).name for t in final["transcribed"]) == [
        "01-chapter.wav",
        "02-chapter.wav",
    ]
    cached = sorted(p.name for p in (tmp_path / "transcripts" / "kessel").glob("*.json"))
    assert cached == [
        "01-chapter.wav.faster-whisper-base.json",
        "02-chapter.wav.faster-whisper-base.json",
    ]


def test_a_retry_re_decodes_only_the_file_that_failed(graph, audio, tmp_path):
    """Resumability, and it needs no checkpointer — re-running *is* the resume, because the
    transcripts that succeeded are on disk."""
    graph(FakeTranscriber(fail_on=("03-chapter.wav",))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )

    retry = FakeTranscriber()
    final = graph(retry).invoke(initial(audio, tmp_path), config=ingestion_config())

    assert retry.decoded == ["03-chapter.wav"], "the two that succeeded must not be decoded again"
    assert not final.get("halted")
    assert final["chapter_count"] == 3


# ------------------------------------------------------------------ a partial recording indexes nothing


def test_a_failed_file_indexes_nothing(graph, audio, tmp_path):
    """The spoiler argument, asserted. Indexing two of three chapters would shift chapter 3's
    recording-absolute times earlier, `assert_retrieval_order` would still pass, and a listener's
    cutoff would be computed against a compressed timeline."""
    store = FakeStore()
    graph(FakeTranscriber(fail_on=("02-chapter.wav",)), store).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )

    assert store.upserted == [], "nothing may be written to metadata"
    assert not (tmp_path / "index" / "kessel").exists(), "no index may be saved"


def test_the_halt_names_the_files_to_retry(graph, audio, tmp_path):
    final = graph(FakeTranscriber(fail_on=("02-chapter.wav",))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )
    assert any("02-chapter.wav" in warning for warning in final["warnings"])


def test_every_file_failing_still_halts_cleanly(graph, audio, tmp_path):
    final = graph(
        FakeTranscriber(fail_on=("01-chapter.wav", "02-chapter.wav", "03-chapter.wav"))
    ).invoke(initial(audio, tmp_path), config=ingestion_config())

    assert final["halted"] is True
    assert len(final["failed_files"]) == 3


# ------------------------------------------------------------------ the measured concurrency cap


def test_the_concurrency_cap_is_the_measured_value():
    """Losing this is a silent 1.44x regression plus CPU thrash on a machine also answering
    questions — four files at two threads beat one file using every core, and two files at four
    threads was *slower* than sequential."""
    from app.config import get_settings

    assert ingestion_config() == {"max_concurrency": get_settings().whisper_parallel_files}


def test_no_more_than_the_cap_decode_at_once(graph, audio, tmp_path, monkeypatch):
    """Asserted by observation rather than by trusting the config dict is honoured."""
    import threading

    live = []
    peak = []
    lock = threading.Lock()

    class Watched(FakeTranscriber):
        def transcribe(self, path: Path) -> Transcript:
            with lock:
                live.append(1)
                peak.append(len(live))
            try:
                import time

                time.sleep(0.05)
                return super().transcribe(path)
            finally:
                with lock:
                    live.pop()

    graph(Watched()).invoke(initial(audio, tmp_path), config={"max_concurrency": 2})

    assert max(peak) <= 2, f"cap of 2 was exceeded: saw {max(peak)} concurrent decodes"
    # Both halves matter. Without the lower bound this passes vacuously if the fan-out stopped
    # being concurrent at all — which would be the 1.44x regression wearing the cap's clothes.
    assert max(peak) == 2, f"the fan-out is not running concurrently: peak was {max(peak)}"


# ------------------------------------------------------------------ progress reporting


def test_progress_is_reported_per_file_and_ends_at_indexing(graph, audio, tmp_path):
    """The frontend polls a stage name; a single "transcribing" for a twenty-minute batch leaves
    the caller unable to tell work from a hang."""
    seen: list[tuple[str, str]] = []
    graph(FakeTranscriber(), on_stage=lambda stage, detail: seen.append((stage, detail))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )

    stages = [stage for stage, _ in seen]
    assert stages[-3:] == ["chunking", "embedding", "indexing"]
    assert any("3 of 3 files done" in detail for _, detail in seen)


def test_the_stage_names_still_match_the_job_service(graph, audio, tmp_path):
    """`frontend/format.py` maps these to display labels; a new name renders as a raw identifier."""
    from app.services.job_service import STAGES

    seen: list[str] = []
    graph(FakeTranscriber(), on_stage=lambda stage, _: seen.append(stage)).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )
    assert set(seen) <= set(STAGES), f"unknown stage(s): {set(seen) - set(STAGES)}"


# ------------------------------------------------------------------ completeness, not just order


def test_a_transcript_missing_from_the_cache_is_caught_at_the_fan_in(graph, audio, tmp_path):
    """The fan-in asserts completeness because that is the property a fan-out can genuinely lose —
    and a recording assembled from a subset is the spoiler bug above, arriving silently."""
    transcriber = FakeTranscriber()
    graph(transcriber).invoke(initial(audio, tmp_path), config=ingestion_config())

    # Delete one cached transcript, then re-run with a transcriber that cannot decode it either.
    entry = tmp_path / "transcripts" / "kessel" / "02-chapter.wav.faster-whisper-base.json"
    entry.unlink()

    final = graph(FakeTranscriber(fail_on=("02-chapter.wav",))).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )
    assert final["halted"] is True


def test_the_remaining_time_estimate_extrapolates_from_completed_files():
    """Ported from test_transcription.py. A two-hour job whose progress line says only
    "transcribing" is indistinguishable from a hung one."""
    from app.graphs.ingestion_graph import estimate_remaining

    assert estimate_remaining(1, 5, 60) == 240.0
    assert estimate_remaining(4, 5, 240) == 60.0
    assert estimate_remaining(5, 5, 300) == 0.0
    assert estimate_remaining(0, 5, 0) == 0.0


def test_progress_carries_a_remaining_estimate(graph, audio, tmp_path):
    seen: list[str] = []
    graph(FakeTranscriber(), on_stage=lambda _, detail: seen.append(detail)).invoke(
        initial(audio, tmp_path), config=ingestion_config()
    )
    assert any("min left" in detail for detail in seen), "the ETA must survive the graph rewrite"
