"""The query graph must never pull in the ingestion half of the app.

Ingestion (transcription, chapter detection, chunking-for-upload) and the query graph
(retrieval, generation) are two halves of one app that currently share no import edge. Nothing
enforces that today except that nobody has written the import — a `.venv/lib` worth of transitive
dependencies (torch, faster-whisper, ctranslate2) sits behind ingestion, and pulling any of it into
the request path that answers a question would be a real regression: heavier imports, slower cold
starts, and a coupling that makes the two halves harder to move independently.

Ingestion now lives entirely under `app/ingest/`. This test matches on substrings (`transcribe`,
`chapter_detect`, ...) that survive a module being renamed or relocated, rather than on today's
exact dotted paths, so a future move of any of these modules does not also require editing this
file.

Run in a subprocess so the import closure is exactly what `import app.graphs.query_graph` pulls
into a fresh interpreter — not whatever pytest, or an earlier test module, happened to import
first into the process already running this file.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

# Every ingestion-side module or package these substrings must never appear inside, whatever it
# gets renamed to. Two are third-party libraries (faster-whisper's model, and ctranslate2, the
# inference runtime under it) rather than app code, which is why they are checked separately
# below instead of only against the app.* closure.
#
# "transcri", not "transcribe": this concept has been named both ways in this repo — the leaf
# module is transcribe.py, but its package used to be app.nodes.transcription, which does not
# contain "transcribe" ("transcrib" vs "transcrip"), only the shorter prefix the two
# words share. A future rename could again land on the noun rather than the verb; "transcri"
# matches either spelling, "transcribe" alone would not. (Its current package, app.ingest, is
# already covered by "ingest" below regardless of which spelling the leaf module uses.)
FORBIDDEN_SUBSTRINGS = (
    "transcri",
    "validate",
    "chapter_detect",
    "chunker",
    "ingest",
    "faster_whisper",
    "ctranslate2",
)

# What today's ingestion side is actually named, so a broken test here names the real modules
# rather than only a substring. All four now live under app.ingest, the package that holds every
# ingestion-side module. Verified absent from the closure under these paths.
KNOWN_INGESTION_MODULES = (
    "app.ingest.transcribe",
    "app.ingest.validate",
    "app.ingest.chapter_detect",
    "app.ingest.pipeline",
)

# The subprocess script. Diffs sys.modules around the one import rather than dumping everything
# already loaded, because a bare interpreter's own startup modules are not interesting and
# diffing is what makes "the import closure of query_graph" a precise, reproducible set.
_PROBE = """
import json
import sys

before = set(sys.modules)
import app.graphs.query_graph
after = set(sys.modules)
print(json.dumps(sorted(after - before)))
"""


@pytest.fixture(scope="module")
def closure() -> list[str]:
    """The import closure of `app.graphs.query_graph`, computed once for this file.

    A fresh interpreter costs ~5s here — torch, faiss and sentence-transformers are the bulk of
    it — so every test in this module shares the one subprocess run rather than paying for it
    per assertion.

    `timeout=300`, not a tighter number: measured 3.4-5.6s warm, but this is a contract test that
    must gate every future file-moving commit, and a `TimeoutExpired` on a cold-cache CI
    runner would be a false RED — the one failure mode this file must never produce.
    """
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=300,
    )
    assert result.returncode == 0, (
        f"importing app.graphs.query_graph failed in a fresh interpreter:\n{result.stderr}"
    )
    return json.loads(result.stdout)


def test_importing_the_query_graph_pulls_in_no_ingestion_module(closure):
    """The core assertion, scoped to app's own modules.

    Scoped to `app.*` rather than the whole closure deliberately: the full closure is ~4,700
    modules once torch, transformers, faiss and langgraph are loaded, and at least one of
    langgraph's own internals (`langgraph.pregel._validate`) legitimately contains "validate" —
    confirmed by running this exact scan against the full closure before writing the assertion
    this way. Scanning only `app.*` avoids that false positive without weakening what the test is
    actually for: nothing *this app* wrote for ingestion should be reachable from here.
    """
    app_modules = [name for name in closure if name == "app" or name.startswith("app.")]

    hits = {
        module: [s for s in FORBIDDEN_SUBSTRINGS if s in module.lower()]
        for module in app_modules
    }
    hits = {module: matched for module, matched in hits.items() if matched}
    assert not hits, f"ingestion-shaped module(s) reachable from query_graph: {hits}"


def test_the_two_ingestion_only_third_party_libraries_are_absent_from_the_whole_closure(closure):
    """faster-whisper and ctranslate2 are not under the `app.` namespace, so the scan above
    cannot see them — checked here against the full closure instead. Both are third-party
    libraries specific enough that a substring match against ~4,700 modules has no plausible
    false positive, unlike the five app-side terms above.
    """
    lowered = [name.lower() for name in closure]
    for library in ("faster_whisper", "ctranslate2"):
        assert not any(library in name for name in lowered), (
            f"{library} is reachable from app.graphs.query_graph"
        )


def test_the_known_ingestion_modules_are_specifically_absent(closure):
    """Names today's actual ingestion modules, so a failure here reads as "the transcription
    package is now imported by the query graph" rather than only as a substring match."""
    present = set(closure) & set(KNOWN_INGESTION_MODULES)
    assert not present, f"ingestion module(s) reachable from query_graph: {sorted(present)}"


def test_the_app_side_closure_is_pinned_as_a_tripwire(closure):
    """Deliberately over-pinned, in the spirit of the rest of this gate: today's closure is
    exactly these 28 app.* modules. A red here is the tripwire doing its job, not a chore to
    clear — read the diff before touching the pin. Two outcomes are legitimate: a module in the
    closure was genuinely renamed or relocated, in which case substitute the one entry that
    changed for its new dotted path (never remove an entry, never widen the set); or an import
    crept into the request path that has no business being there, in which case the fix is in
    the source, not in this file. Bumping the pin without reading the diff first defeats the
    point of pinning it.
    """
    app_modules = {name for name in closure if name == "app" or name.startswith("app.")}
    assert app_modules == {
        "app",
        "app.settings",
        "app.schemas",
        "app.graphs",
        "app.graphs.query_graph",
        "app.graphs.routing",
        "app.state",
        "app.state.query_state",
        "app.models",
        "app.models.embeddings",
        "app.models.llm",
        "app.nodes",
        "app.nodes.generation",
        "app.nodes.generation.context_assembly",
        "app.nodes.generation.generate",
        "app.nodes.generation.self_check",
        "app.nodes.generation.terminal",
        "app.nodes.retrieval",
        "app.nodes.retrieval.faiss_search",
        "app.nodes.retrieval.query_analysis",
        "app.nodes.retrieval.relevance_score",
        "app.nodes.retrieval.requery",
        "app.nodes.retrieval.spoiler_filter",
        "app.retrievers",
        "app.retrievers.faiss_index",
        "app.observability",
        "app.prompts",
        "app.prompts.loader",
    }
