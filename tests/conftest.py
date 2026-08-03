import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from app.nodes.chunking.chunk import Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.services.faiss_service import build_index

FIXTURE = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "kessel_point.json"
MODEL = "all-MiniLM-L6-v2"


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
    keeps the suite fast and runnable in CI.
    """

    def __init__(self, completion: str = "A canned answer. [ch1 0:12]", structured_result=None):
        self.completion = completion
        self.structured_result = structured_result
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def available(self) -> bool:
        return True

    def complete(self, prompt: str, system: str = "") -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        return self.completion

    def structured(self, prompt: str, schema, system: str = ""):
        self.prompts.append(prompt)
        self.systems.append(system)
        return self.structured_result


@pytest.fixture
def scripted_llm():
    return ScriptedLLM()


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
