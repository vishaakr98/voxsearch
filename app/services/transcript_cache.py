"""Transcripts kept on disk, so a failed ingestion does not re-decode the audio.

Transcription is ~95% of an ingestion's wall clock: measured at 5.6x realtime, a twelve-hour
audiobook is about two hours. Today a single failed file fails the whole job
(`ingestion.py:181` re-raises), and the retry starts from file one — so a job that dies on file
eleven of twelve throws away two hours of work that was already correct.

This is the smaller half of the fix and the one that delivers the user-visible win. The other
half is making the job resumable at all, which is the ingestion graph. A cache is enough on its
own because re-running ingestion is already how you retry: with the transcripts on disk the
second run skips straight past the expensive stage.

It also makes `/process-audio/{content_id}` do what its docstring has always claimed — re-chunk and
re-embed without re-transcribing — instead of silently paying for the transcription again.

**The cache key is the whole design.** Serving a stale transcript is worse than serving none: it
would silently index the wrong audio, and every downstream guarantee — chapter ids, timestamps,
the spoiler filter — is computed from it. So the key is
`(filename, size, mtime, transcript_model)`:

- `transcript_model` already encodes the decoding mode, `faster-whisper-base` against
  `faster-whisper-base-batched8`. A `fast=true` re-run therefore **misses on purpose**: batched
  decoding produces coarser segments, and the repo is explicit that a recording ingested one way is
  not interchangeable with the same recording ingested the other.
- `size` and `mtime` catch a file replaced under the same name, which is exactly what happens
  when someone re-uploads a corrected recording.

A miss is always safe — it costs a decode. A false hit is not recoverable, which is why every
part of the key is compared on read rather than trusted from the path.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.nodes.transcription.transcribe import TranscribedSegment, Transcript

logger = logging.getLogger(__name__)

# Bumped when the stored shape changes, so an older file misses rather than being misread. A
# transcript that deserialises into the wrong fields would be worse than no cache at all.
FORMAT = 1


def _entry_path(root: Path, content_id: str, source: Path, transcript_model: str) -> Path:
    """One file per (source file, decoding mode).

    The model goes in the filename rather than only in the payload so both modes can be cached
    side by side — someone comparing fast against precise ingestion pays for each decode once,
    not once per switch.
    """
    return root / content_id / f"{source.name}.{transcript_model}.json"


def _fingerprint(source: Path) -> dict:
    stat = source.stat()
    # Nanoseconds rather than st_mtime: the float loses resolution on large timestamps, and two
    # writes within the same second are exactly the case a re-upload produces.
    return {"name": source.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load(root: Path, content_id: str, source: Path, transcript_model: str) -> Transcript | None:
    """The cached transcript for this exact file and decoding mode, or None.

    Never raises. A corrupt, truncated or unreadable entry is a cache miss — the audio is still
    there and re-decoding is always correct, so there is no failure here worth propagating into
    an ingestion.
    """
    path = _entry_path(root, content_id, source, transcript_model)
    if not path.is_file():
        return None

    try:
        payload = json.loads(path.read_text())
        if payload.get("format") != FORMAT:
            return None
        if payload.get("source") != _fingerprint(source):
            logger.info("transcript cache: %s changed on disk, re-transcribing", source.name)
            return None
        if payload.get("transcript_model") != transcript_model:
            return None

        stored = payload["transcript"]
        return Transcript(
            segments=tuple(
                TranscribedSegment(
                    text=segment["text"],
                    start=segment["start"],
                    end=segment["end"],
                    avg_logprob=segment.get("avg_logprob", 0.0),
                    no_speech_prob=segment.get("no_speech_prob", 0.0),
                )
                for segment in stored["segments"]
            ),
            model=stored["model"],
            language=stored.get("language", "en"),
            duration=stored.get("duration", 0.0),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.warning("transcript cache: ignoring unreadable entry %s: %s", path.name, error)
        return None


def store(
    root: Path, content_id: str, source: Path, transcript_model: str, transcript: Transcript
) -> None:
    """Writes the transcript, atomically. Never raises.

    Written to a temporary name and renamed, because the process this exists to survive is one
    that dies mid-ingestion — and a half-written JSON file that happened to parse would be the
    one failure mode a cache must not have. `os.replace` via `Path.replace` is atomic within a
    filesystem.

    A failure to cache is never a failure to ingest: the transcript is already in hand and the
    caller's work is done. It costs the next run a decode, which is what would have happened
    anyway.
    """
    path = _entry_path(root, content_id, source, transcript_model)
    payload = {
        "format": FORMAT,
        "source": _fingerprint(source),
        "transcript_model": transcript_model,
        "transcript": {
            "model": transcript.model,
            "language": transcript.language,
            "duration": transcript.duration,
            "segments": [
                {
                    "text": segment.text,
                    "start": segment.start,
                    "end": segment.end,
                    "avg_logprob": segment.avg_logprob,
                    "no_speech_prob": segment.no_speech_prob,
                }
                for segment in transcript.segments
            ],
        },
    }

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_text(json.dumps(payload))
        temporary.replace(path)
    except OSError as error:
        logger.warning("transcript cache: could not write %s: %s", path.name, error)
