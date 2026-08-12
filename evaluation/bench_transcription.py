"""Transcription benchmarks: sustained throughput, and the quality cost of decoding options.

Two measurements, because one file cannot answer either question.

**Sustained throughput.** A single warm file on this M3 measures 15-17x realtime, but a real
ingestion of the same audio has been observed at ~5.5x. Repeated runs of identical work drifted
from 82s to 124s as the machine heated. Sustained throughput across a whole recording is therefore the
only figure worth tuning against, and the per-file curve is what shows the throttling.

**Decoding quality.** `beam_size=1` is ~1.5x faster and changes ~4% of transcribed words. Faster
is not better if those words are wrong, and nothing in the repo says which. Synthesising audio
from text already in the repo gives an exact reference, so WER is computable without a corpus.

    python -m evaluation.bench_transcription sustained data/uploads/the-odyssey-787c7884
    python -m evaluation.bench_transcription wer
    python -m evaluation.bench_transcription configs <audio-file>
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.nodes.transcription.transcribe import WhisperTranscriber

REFERENCE = (
    "The lighthouse at Kessel Point had stood for ninety years before anyone thought to name it. "
    "The keeper's name was Elias Thorn, and he had served the light for thirty-one years."
)

# Whisper writes digits where a reader says words, so an unnormalised WER counts "90" against
# "ninety" as an error. Measured at 4.4% on this reference, all of it formatting and none of it
# real -- see learnings/10-audio-transcription.md. Comparing decoding options through that noise
# would be meaningless, so both sides are normalised to digits before scoring.
UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}


def normalise(text: str) -> str:
    """Lowercase, strip punctuation, and spell numbers as digits on both sides of the comparison."""
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    words = text.split()

    out: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word in TENS:
            value = TENS[word]
            if index + 1 < len(words) and words[index + 1] in UNITS and UNITS[words[index + 1]] < 10:
                value += UNITS[words[index + 1]]
                index += 1
            out.append(str(value))
        elif word in UNITS:
            out.append(str(UNITS[word]))
        else:
            out.append(word)
        index += 1
    return " ".join(out)


def word_error_rate(reference: str, hypothesis: str) -> float:
    import jiwer

    return float(jiwer.wer(normalise(reference), normalise(hypothesis)))


@dataclass
class Run:
    name: str
    seconds: float
    audio_seconds: float
    segments: int
    text: str

    @property
    def speed(self) -> float:
        return self.audio_seconds / self.seconds if self.seconds else 0.0


def transcribe_once(path: Path, **options) -> Run:
    transcriber = WhisperTranscriber(**options)
    started = time.perf_counter()
    transcript = transcriber.transcribe(path)
    elapsed = time.perf_counter() - started
    return Run(
        name=path.name,
        seconds=elapsed,
        audio_seconds=transcript.duration,
        segments=len(transcript.segments),
        text=transcript.text,
    )


def audio_files(directory: Path) -> list[Path]:
    allowed = get_settings().audio_suffixes
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in allowed)


def sustained(directory: Path, **options) -> None:
    """Transcribes a whole content in sequence, reporting the throughput curve file by file.

    The curve is the point. A mean hides the fact that the last file of a long recording can run at a
    fraction of the first file's rate on a thermally limited machine.
    """
    files = audio_files(directory)
    if not files:
        raise SystemExit(f"no audio in {directory}")

    # One shared transcriber, as ingestion.py does -- reloading per file would measure model
    # loading rather than throughput.
    transcriber = WhisperTranscriber(**options)
    print(f"{len(files)} files from {directory}")
    print(f"{'file':44} {'audio':>8} {'wall':>8} {'speed':>8} {'cumulative':>11}")

    total_audio = total_wall = 0.0
    for path in files:
        started = time.perf_counter()
        transcript = transcriber.transcribe(path)
        elapsed = time.perf_counter() - started
        total_audio += transcript.duration
        total_wall += elapsed
        print(
            f"{path.name[:44]:44} {transcript.duration:7.0f}s {elapsed:7.1f}s "
            f"{transcript.duration / elapsed:7.1f}x {total_audio / total_wall:10.1f}x"
        )

    print(
        f"\nsustained: {total_audio / 3600:.2f}h of audio in {total_wall / 60:.1f} min "
        f"= {total_audio / total_wall:.1f}x realtime"
    )
    print(f"projected for a 12-hour content: {12 * 3600 / (total_audio / total_wall) / 60:.0f} min")


def configs(path: Path) -> None:
    """Times decoding options against each other on one file, and reports how far the text moved."""
    import difflib

    variants: list[tuple[str, dict]] = [
        ("current defaults", {}),
        ("beam_size=1", {"beam_size": 1}),
        ("beam_size=1 + batched(8)", {"beam_size": 1, "batch_size": 8}),
    ]
    baseline: Run | None = None
    print(f"{'configuration':32} {'wall':>8} {'speed':>8} {'segs':>6} {'avg seg':>8} {'agree':>7}")
    for name, options in variants:
        run = transcribe_once(path, **options)
        baseline = baseline or run
        agreement = difflib.SequenceMatcher(None, baseline.text.split(), run.text.split()).ratio()
        print(
            f"{name:32} {run.seconds:7.1f}s {run.speed:7.1f}x {run.segments:6d} "
            f"{run.audio_seconds / max(run.segments, 1):7.1f}s {agreement * 100:6.1f}%"
        )


def wer(**_) -> None:
    """Scores decoding options against synthesised speech, the one case with an exact reference."""
    if shutil.which("say") is None:
        raise SystemExit("requires macOS `say` for ground-truth audio")

    with tempfile.TemporaryDirectory() as workspace:
        audio = Path(workspace) / "reference.aiff"
        subprocess.run(["say", "-o", str(audio), REFERENCE], check=True)

        print(f"reference: {len(REFERENCE.split())} words of synthesised speech")
        print(f"{'configuration':32} {'wall':>8} {'WER':>8}  transcript")
        for name, options in (("beam_size=5 (current)", {}), ("beam_size=1", {"beam_size": 1})):
            run = transcribe_once(audio, **options)
            score = word_error_rate(REFERENCE, run.text)
            print(f"{name:32} {run.seconds:7.2f}s {score * 100:7.1f}%  {run.text.strip()[:60]}")

    print("\nTTS audio is unrealistically clean: this bounds the quality cost, it does not")
    print("prove robustness on real narration. Pair it with `configs` on a real recording.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_sustained = sub.add_parser("sustained", help="throughput curve over a whole content")
    run_sustained.add_argument("directory", type=Path)
    run_sustained.add_argument("--beam-size", type=int, default=None)
    run_sustained.add_argument("--batch-size", type=int, default=None)

    run_configs = sub.add_parser("configs", help="compare decoding options on one file")
    run_configs.add_argument("audio", type=Path)

    sub.add_parser("wer", help="quality cost of decoding options against a known reference")

    args = parser.parse_args(argv)
    if args.command == "sustained":
        options = {
            key: value
            for key, value in (("beam_size", args.beam_size), ("batch_size", args.batch_size))
            if value is not None
        }
        sustained(args.directory, **options)
    elif args.command == "configs":
        configs(args.audio)
    else:
        wer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
