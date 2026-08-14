"""Import smoke tests for the two evals modules no other test reaches.

`tracking.py` only runs against a live MLflow server and `bench_transcription.py` needs real
audio and prints its results rather than returning them, so neither has a behavioural test.
During the restructure both still had their import lines checked by hand on every commit that
touched them; that check has no equivalent once this ships to main, so a rename breaking either
import would otherwise fail silently. This only pins that the import succeeds, not what either
module does.
"""


def test_tracking_imports_cleanly():
    import evals.tracking  # noqa: F401


def test_bench_transcription_imports_cleanly():
    import evals.bench_transcription  # noqa: F401
