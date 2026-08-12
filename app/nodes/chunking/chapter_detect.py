from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.nodes.chunking.chunk import Segment
from app.nodes.transcription.transcribe import Transcript

# Leading or trailing number in a filename: "01-chapter.mp3", "chapter_03.mp3", "part 2.m4a".
FILENAME_NUMBER = re.compile(r"(?:^|[^0-9])(\d{1,3})(?:[^0-9]|$)")


@dataclass(frozen=True)
class ContentPart:
    """One audio file and where it sits in the recording."""

    path: Path
    transcript: Transcript
    chapter_id: int


def chapter_from_filename(path: str | Path) -> int | None:
    """Extracts a chapter number from a filename, or None if there isn't one.

    Deliberately conservative: it returns the *last* number in the stem, because prefixes like
    "audiobook_2024_ch03" would otherwise match the year.
    """
    numbers = FILENAME_NUMBER.findall(Path(path).stem)
    if not numbers:
        return None
    return int(numbers[-1])


def detect_chapters(paths: Sequence[str | Path]) -> list[int]:
    """Assigns a chapter number to each file.

    Filenames are the only signal available before transcription, and they are frequently
    absent or inconsistent. When they cannot be trusted for *every* file, position order is used
    instead — a partial numbering is more dangerous than none, because it silently reorders the
    recording.

    Chapter ids drive the spoiler filter, so a wrong boundary leaks content. This result should
    be presented to the user for confirmation rather than trusted outright.
    """
    if not paths:
        return []
    detected = [chapter_from_filename(path) for path in paths]
    if any(number is None for number in detected) or len(set(detected)) != len(detected):
        return list(range(1, len(paths) + 1))
    order = sorted(range(len(paths)), key=lambda i: detected[i])
    ranks = [0] * len(paths)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def assemble_content(parts: Sequence[ContentPart]) -> list[Segment]:
    """Flattens per-file transcripts into one content-absolute segment list.

    Each file's timestamps start at zero. The index requires globally non-decreasing time and
    asserts it at build time, so every file after the first is shifted by the total duration
    before it. Without this the spoiler filter silently returns forbidden chunks.
    """
    ordered = sorted(parts, key=lambda part: part.chapter_id)
    segments: list[Segment] = []
    offset = 0.0
    for part in ordered:
        segments.extend(part.transcript.to_segments(part.chapter_id, time_offset=offset))
        offset += part_duration(part.transcript)
    return segments


def part_duration(transcript: Transcript) -> float:
    """Duration to advance the clock by.

    Prefers the last segment's end over the reported file duration: VAD trimming can leave the
    reported duration longer than the transcribed span, and overshooting would open a silent gap
    in the timeline.
    """
    if transcript.segments:
        return max(transcript.duration, transcript.segments[-1].end)
    return transcript.duration
