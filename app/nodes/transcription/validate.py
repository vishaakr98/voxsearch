from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from app.settings import get_settings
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
    """Finds n-grams repeated *close together*, which indicates a stuck decode.

    Frequency alone is the wrong test. Measured on a LibriVox recording of the Odyssey, the
    Homeric formula "tell me, and tell me true" recurs three times and tripped the check —
    epic verse, liturgy and song choruses all repeat deliberately.

    A decoding loop repeats back to back ("and then he said and then he said"), while a
    stylistic formula recurs at intervals. Distance between occurrences separates them, so a
    repeat only counts when it lands within a clause of the one before it.

    Proximity has to be measured as a *run* of consecutive occurrences, not as a total. Summing
    every small gap across the transcript conflates two different shapes: a chorus doubled at
    three separate points sums to the same figure as one clause looped three times, and a loop
    whose period exceeds the window scores nothing at all however long it runs.
    """
    words = text.lower().split()
    if len(words) < size:
        return ()

    positions: dict[str, list[int]] = {}
    for index in range(len(words) - size + 1):
        positions.setdefault(" ".join(words[index : index + size]), []).append(index)

    # A stuck decoder loops on a clause, so the repeat period is a clause length — about thirty
    # words at the default n-gram size. The Homeric formula that prompted this recurs every ~66
    # words and falls outside; a decoder stuck on a nineteen-word clause falls inside.
    max_period = size * 6
    looping = []
    for gram, where in positions.items():
        run = 1
        for previous, current in zip(where, where[1:]):
            run = run + 1 if current - previous <= max_period else 1
            if run >= threshold:
                looping.append(gram)
                break
    return tuple(looping)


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
