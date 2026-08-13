from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.settings import get_settings
from app.nodes.chunking.chunk import Segment


@dataclass(frozen=True)
class TranscribedSegment:
    """One ASR segment plus the confidence signals the quality gate needs.

    These three signals exist because no reference transcript is available for a user upload,
    so WER cannot be computed — they are what the model itself reports about its own decode.
    """

    text: str
    start: float
    end: float
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 0.0


@dataclass(frozen=True)
class Transcript:
    segments: tuple[TranscribedSegment, ...]
    model: str
    language: str = "en"
    duration: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(segment.text.strip() for segment in self.segments if segment.text.strip())

    def to_segments(self, chapter_id: int = 1, time_offset: float = 0.0) -> list[Segment]:
        """Converts to the Segment type the chunker consumes.

        `time_offset` exists for multi-file books: each file's timestamps restart at zero, but
        the index requires book-absolute time (see faiss_service.assert_retrieval_order), so
        every file after the first must be shifted by the cumulative duration before it.
        """
        return [
            Segment(
                text=segment.text.strip(),
                start=segment.start + time_offset,
                end=segment.end + time_offset,
                chapter_id=chapter_id,
            )
            for segment in self.segments
            if segment.text.strip()
        ]


class WhisperTranscriber:
    """Faster-Whisper wrapper producing Transcript objects.

    Faster-Whisper runs the same weights through CTranslate2, roughly 4x faster at equal
    accuracy. CTranslate2 has no Metal backend, so this is CPU-bound on Apple Silicon and int8
    quantisation is where the speed comes from — running natively rather than in Docker buys no GPU
    here, only the absence of container overhead.
    """

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        vad_filter: bool | None = None,
        batch_size: int | None = None,
        beam_size: int | None = None,
        language: str | None = None,
        cpu_threads: int | None = None,
        num_workers: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_size = model_size or settings.whisper_model
        self.device = device or settings.whisper_device
        self.compute_type = compute_type or settings.whisper_compute_type
        self.vad_filter = settings.whisper_vad_filter if vad_filter is None else vad_filter
        self.batch_size = settings.whisper_batch_size if batch_size is None else batch_size
        self.beam_size = settings.whisper_beam_size if beam_size is None else beam_size
        self.language = (settings.whisper_language if language is None else language) or None
        self.cpu_threads = settings.whisper_cpu_threads if cpu_threads is None else cpu_threads
        self.num_workers = settings.whisper_num_workers if num_workers is None else num_workers
        # BatchedInferencePipeline takes its clip timestamps from VAD, and without them refuses
        # anything longer than 30 seconds. Batching and VAD are separate documented knobs, so the
        # combination is rejected here rather than as a RuntimeError partway through an ingestion.
        if self.batch_size > 0 and not self.vad_filter:
            raise ValueError(
                "batched decoding requires the VAD filter: set VOXSEARCH_WHISPER_VAD_FILTER=true "
                "or VOXSEARCH_WHISPER_BATCH_SIZE=0"
            )
        self._model = None
        self._pipeline = None

    @property
    def transcript_model(self) -> str:
        """Names the decoding mode alongside the weights.

        Batched decoding produces coarser segments, so a book ingested one way is not
        interchangeable with the same book ingested the other.
        """
        return f"faster-whisper-{self.model_size}" + (
            f"-batched{self.batch_size}" if self.batch_size else ""
        )

    @property
    def model(self):
        """Loaded on first use so constructing a transcriber costs nothing."""
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                num_workers=self.num_workers,
                local_files_only=get_settings().offline_models,
            )
        return self._model

    @property
    def pipeline(self):
        """Batched decoding, when enabled. Trades segment granularity for throughput."""
        if self._pipeline is None:
            from faster_whisper import BatchedInferencePipeline

            self._pipeline = BatchedInferencePipeline(model=self.model)
        return self._pipeline

    def transcribe(self, audio_path: str | Path) -> Transcript:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(path)

        # VAD trimming matters for quality, not just speed: Whisper hallucinates confident text
        # over silence, and skipping non-speech removes the opportunity.
        #
        # `temperature` and `condition_on_previous_text` are deliberately left at their defaults.
        # Both were measured on a full LibriVox chapter and neither made any difference to
        # throughput, despite the batched pipeline hardcoding both — the speed there comes from
        # batching, not from what it disables.
        options = {
            "vad_filter": self.vad_filter,
            "beam_size": self.beam_size,
            "language": self.language,
        }
        if self.batch_size > 0:
            segments, info = self.pipeline.transcribe(
                str(path), batch_size=self.batch_size, **options
            )
        else:
            segments, info = self.model.transcribe(str(path), **options)

        collected = tuple(
            TranscribedSegment(
                text=segment.text,
                start=float(segment.start),
                end=float(segment.end),
                avg_logprob=float(getattr(segment, "avg_logprob", 0.0) or 0.0),
                no_speech_prob=float(getattr(segment, "no_speech_prob", 0.0) or 0.0),
                compression_ratio=float(getattr(segment, "compression_ratio", 0.0) or 0.0),
            )
            for segment in segments
        )
        return Transcript(
            segments=collected,
            model=self.transcript_model,
            language=getattr(info, "language", "en") or "en",
            duration=float(getattr(info, "duration", 0.0) or 0.0),
        )
