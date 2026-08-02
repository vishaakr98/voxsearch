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


@pytest.fixture(scope="session")
def query_graph(embedder, index_provider):
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(embedder, index_provider)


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
