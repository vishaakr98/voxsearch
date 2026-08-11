import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from app.nodes.chunking.chunk import Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.services.faiss_service import build_index

FIXTURE = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "kessel_point.json"
MODEL = "all-MiniLM-L6-v2"


@pytest.fixture(autouse=True, scope="session")
def never_call_anyone_from_the_test_suite():
    """The suite must not send anything to LangSmith or OpenAI, whatever this machine is configured
    to do.

    `Settings` reads `.env`, and `create_app` hands those settings to `tracing.configure` — so a
    developer with tracing enabled and a real key made the API tests upload their own traces.
    Observed doing exactly that, against a live endpoint, before this existed.

    The same hazard now has a bill attached. `get_llm()` is reachable from `Services.create()` and
    from `evaluation/sweep.py`, and reads the same `.env`, so a real `OPENAI_API_KEY` would make the
    suite spend money. Pinning the provider to "none" is what that setting exists for; the key is
    cleared as well so nothing can infer a provider from its presence.

    An environment variable outranks `.env` in pydantic-settings, so setting it here is enough to
    override the file for every test without any of them having to know. Note `get_settings()` is
    lru_cached, so this covers everything constructed after first test setup — which has always
    been true of the tracing half.
    """
    import os

    os.environ["VOXSEARCH_ENABLE_TRACING"] = "false"
    os.environ["VOXSEARCH_LLM_PROVIDER"] = "none"
    os.environ.pop("OPENAI_API_KEY", None)
    yield


@pytest.fixture
def anyio_backend():
    """Pins async tests to asyncio, for anyio's plugin rather than pytest-asyncio.

    anyio already ships a pytest11 plugin as a dependency of the stack, so a second async plugin
    would be a dependency bought for nothing.

    Overriding anyio's own fixture is what pins the backend. Its default parametrises over
    `get_available_backends()`, which today returns `('asyncio',)` only because trio is not
    installed — so the async test matrix is currently decided by what happens to be in the venv.
    trio is a plausible future transitive arrival, and the day it appears every async test would
    silently start running twice. Naming the backend here makes that a decision rather than a
    side effect.

    Nothing uses this yet. It lands with the pytest config so that Phase 1, which turns
    `ask_stream` into a coroutine, adds tests rather than infrastructure.
    """
    return "asyncio"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(f"sentence-transformers/{MODEL}")


@pytest.fixture(scope="session")
def kessel_segments() -> list[Segment]:
    payload = json.loads(FIXTURE.read_text())
    return [Segment(**item) for item in payload["segments"]]


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder(model_name=MODEL, device="cpu")


@pytest.fixture(scope="session")
def kessel_chunks(tokenizer, kessel_segments):
    return Chunker(tokenizer, size_tokens=64, overlap_tokens=13).chunk(kessel_segments)


@pytest.fixture(scope="session")
def kessel_index(embedder, kessel_chunks):
    vectors = embedder.encode_chunks(kessel_chunks)
    return build_index(kessel_chunks, vectors, embedder.model_name)


@pytest.fixture(scope="session")
def index_provider(kessel_index):
    def provide(book_id: str):
        if book_id != "kessel-point":
            raise KeyError(book_id)
        return kessel_index

    return provide


class ScriptedLLM:
    """Stand-in for a real model: returns canned output and records what it was asked.

    Lets every LLM node be tested deterministically and without a 4.7 GB download, which
    keeps the suite fast and runnable in CI. `handlers` maps a schema name to either a value
    or a callable receiving the prompt, so one instance can serve several LLM nodes.
    """

    def __init__(self, completion: str = "A canned answer. [ch1 0:12]", handlers=None):
        self.completion = completion
        self.handlers = handlers or {}
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.schemas: list[str] = []

    def available(self) -> bool:
        return True

    def complete(self, prompt: str, system: str = "") -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        # Honours the token sink the way OllamaLLM does, so tests of the streaming endpoint
        # exercise the real path rather than a version of it that never emits anything.
        from app.services.llm_service import _token_sink

        sink = _token_sink.get()
        if sink is not None:
            sink("start", "")
            for word in self.completion.split(" "):
                sink("token", word + " ")
        return self.completion

    def structured(self, prompt: str, schema, system: str = ""):
        self.prompts.append(prompt)
        self.systems.append(system)
        self.schemas.append(schema.__name__)
        handler = self.handlers.get(schema.__name__)
        if handler is None:
            return None
        return handler(prompt) if callable(handler) else handler


def label_every_excerpt(label: str):
    """Builds a RelevanceVerdicts handler that assigns one label to every excerpt in the prompt."""
    from app.nodes.retrieval.relevance_score import ChunkVerdict, RelevanceVerdicts

    def handler(prompt: str):
        import re

        indices = [int(m) for m in re.findall(r"^(\d+)\. ", prompt, flags=re.MULTILINE)]
        excerpts = dict(re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.MULTILINE))
        return RelevanceVerdicts(
            verdicts=[
                ChunkVerdict(index=i, label=label, quote=excerpts.get(str(i), "") if label == "answers" else "")
                for i in indices
            ]
        )

    return handler


def classify_like_the_rules(prompt: str):
    """A QueryClassification handler that agrees with the rule-based classifier.

    Delegating to the regexes rather than returning a fixed label keeps the stand-in behaving like a
    competent model across every query a test throws at it — a summary question still widens top_k,
    a factual one still narrows it — so tests assert on the pipeline rather than on a canned answer.
    """
    from app.graphs.states import new_query_state
    from app.nodes.retrieval.query_analysis import QueryClassification, analyse_query

    question = prompt.split("Question:", 1)[-1].strip()
    ruled = analyse_query(new_query_state(question, "b"))
    return QueryClassification(
        reason="scripted stand-in", query_type=ruled["query_type"], query_scope=ruled["query_scope"]
    )


@pytest.fixture
def scripted_llm():
    """A stand-in that answers every stage, so the happy path flows end to end.

    Needs a handler per schema the enabled nodes use: an unscripted schema returns None, which the
    nodes correctly treat as "model unavailable" and record as an error — so a missing handler shows
    up as a degraded pipeline rather than as an obvious test failure.
    """
    return ScriptedLLM(
        handlers={
            "RelevanceVerdicts": label_every_excerpt("answers"),
            "QueryClassification": classify_like_the_rules,
        }
    )


@pytest.fixture(scope="session")
def query_graph(embedder, index_provider):
    """Built with no LLM, so it exercises the degraded path."""
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(embedder, index_provider)


@pytest.fixture
def answering_graph(embedder, index_provider, scripted_llm):
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(embedder, index_provider, llm=scripted_llm), scripted_llm


@pytest.fixture(scope="session")
def late_start_graph(embedder):
    """A book whose first chunk starts at 10s, so until_time_seconds below that excludes
    everything. The Kessel fixture cannot reach a zero cutoff because its first chunk
    starts at 0.0."""
    from app.graphs.query_graph import build_query_graph
    from app.nodes.chunking.chunk import Chunk

    chunks = [
        Chunk("the keeper trimmed the wick", 1, 10.0, 14.0, 6, 0),
        Chunk("the ship struck the outer shoal", 2, 20.0, 24.0, 7, 1),
    ]
    index = build_index(chunks, embedder.encode([c.text for c in chunks]), embedder.model_name)
    return build_query_graph(embedder, lambda book_id: index)
