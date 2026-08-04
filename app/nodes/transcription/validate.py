from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from app.config import get_settings
from app.nodes.transcription.transcribe import Transcript


@dataclass(frozen=True)
class QualityReport:
    """What can actually be known about a transcript with no reference to compare against.

    The specification gates on WER < 30% and ROUGE-L > 70%, which cannot be computed for a user
    upload — both need ground-truth text. These signals are the honest substitute: the model's
    own confidence, plus failure signatures that are visible in the output itself.
    """

    passed: bool
    mean_logprob: float
    low_confidence_ratio: float
    silence_ratio: float
    max_compression_ratio: float
    empty_segments: int
    repeated_phrases: tuple[str, ...] = ()
    problems: tuple[str, ...] = field(default=())


def repeated_phrases(text: str, size: int, threshold: int) -> tuple[str, ...]:
    """Finds n-grams repeated often enough to indicate a stuck decode.

    A Whisper decoding loop emits the same clause over and over. Catching it directly is more
    reliable than inferring it from compression ratio alone, and it names the offending phrase.
    """
    words = text.lower().split()
    if len(words) < size:
        return ()
    grams = Counter(" ".join(words[i : i + size]) for i in range(len(words) - size + 1))
    return tuple(gram for gram, count in grams.most_common() if count >= threshold)


def assess(transcript: Transcript) -> QualityReport:
    settings = get_settings()
    segments = transcript.segments

    if not segments:
        return QualityReport(
            passed=False,
            mean_logprob=0.0,
            low_confidence_ratio=1.0,
            silence_ratio=1.0,
            max_compression_ratio=0.0,
            empty_segments=0,
            problems=("transcript is empty",),
        )

    logprobs = [s.avg_logprob for s in segments]
    mean_logprob = sum(logprobs) / len(logprobs)
    low_confidence = sum(1 for s in segments if s.avg_logprob < settings.min_avg_logprob)
    silent = sum(1 for s in segments if s.no_speech_prob > settings.max_no_speech_prob)
    worst_compression = max(s.compression_ratio for s in segments)
    empty = sum(1 for s in segments if not s.text.strip())
    loops = repeated_phrases(
        transcript.text, settings.repetition_ngram, settings.max_ngram_repeats
    )

    low_confidence_ratio = low_confidence / len(segments)
    silence_ratio = silent / len(segments)

    problems: list[str] = []
    if mean_logprob < settings.min_avg_logprob:
        problems.append(f"mean confidence {mean_logprob:.2f} below {settings.min_avg_logprob}")
    if low_confidence_ratio > settings.max_low_confidence_ratio:
        problems.append(
            f"{low_confidence_ratio:.0%} of segments are low confidence "
            f"(limit {settings.max_low_confidence_ratio:.0%})"
        )
    if silence_ratio > settings.max_silence_ratio:
        problems.append(
            f"{silence_ratio:.0%} of segments look like non-speech "
            f"(limit {settings.max_silence_ratio:.0%})"
        )
    if worst_compression > settings.max_compression_ratio:
        problems.append(
            f"compression ratio {worst_compression:.2f} exceeds "
            f"{settings.max_compression_ratio} — likely a repetition loop"
        )
    if loops:
        problems.append(f"repeated phrase: {loops[0]!r}")
    if empty:
        problems.append(f"{empty} empty segments")

    return QualityReport(
        passed=not problems,
        mean_logprob=round(mean_logprob, 3),
        low_confidence_ratio=round(low_confidence_ratio, 3),
        silence_ratio=round(silence_ratio, 3),
        max_compression_ratio=round(worst_compression, 3),
        empty_segments=empty,
        repeated_phrases=loops,
        problems=tuple(problems),
    )
