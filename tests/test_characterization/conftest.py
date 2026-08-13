"""Fixtures for the characterization gate.

Two jobs. First, pin every setting the graph's behaviour reads, because `Settings` reads `.env`
and `.env` on this repo sets ENABLE_RERANKING and ENABLE_LLM_QUERY_ANALYSIS — so the contents of
`final["errors"]` are currently a property of the developer's machine. The session guard in
tests/conftest.py pins the provider and tracing only.

Second, provide a graph that costs nothing to build. `build_query_graph` never touches the
embedder at build time (it captures `embedder.tokenizer` inside a lambda), and it never touches
the index provider, so topology and node-callability can be pinned against a 4-dimensional
in-memory index and a stub encoder — no 90 MB model load, no FAISS file, no network. The real
`embedder`/`kessel_index` session fixtures from tests/conftest.py are used only where the
assertion is about real retrieval.
"""

import math

import numpy as np
import pytest

from app.nodes.chunking.chunk import Chunk
from app.services.faiss_service import build_index

# Every setting that changes what a node returns. Values are today's effective values with a
# clean environment: config.py defaults, except the two `.env` already turns on, which are pinned
# to the same value `.env` gives them so the goldens describe the app as shipped.
PINNED_SETTINGS = {
    "VOXSEARCH_LLM_PROVIDER": "none",
    "VOXSEARCH_ENABLE_TRACING": "false",
    "VOXSEARCH_ENABLE_RERANKING": "true",
    "VOXSEARCH_ENABLE_LLM_QUERY_ANALYSIS": "true",
    "VOXSEARCH_ENABLE_SELF_CHECK": "true",
    "VOXSEARCH_RELEVANCE_THRESHOLD": "0.4",
    "VOXSEARCH_RELEVANCE_BATCH_SIZE": "12",
    "VOXSEARCH_MIN_RELEVANT_CHUNKS": "2",
    "VOXSEARCH_MAX_REQUERIES": "2",
    "VOXSEARCH_REQUERY_TOP_K_INCREMENT": "5",
    "VOXSEARCH_MAX_ANSWER_RETRIES": "2",
    "VOXSEARCH_MIN_CITATION_COVERAGE": "0.5",
    "VOXSEARCH_LLM_CONTEXT_TOKENS": "8192",
    "VOXSEARCH_LLM_ANSWER_RESERVE_TOKENS": "800",
}


@pytest.fixture(scope="module", autouse=True)
def pinned_settings():
    """Overrides `.env` for this package only.

    An environment variable outranks `.env` in pydantic-settings, so setting them here is enough.
    `get_settings` is lru_cached and every node calls it *inside* the node body rather than at
    build time, so clearing the cache on the way in is what makes the pins take effect and
    clearing it on the way out is what stops them leaking into the other 383 tests.
    """
    from app.settings import get_settings

    with pytest.MonkeyPatch.context() as patch:
        for key, value in PINNED_SETTINGS.items():
            patch.setenv(key, value)
        patch.delenv("OPENAI_API_KEY", raising=False)
        get_settings.cache_clear()
        yield get_settings()
    get_settings.cache_clear()


# ------------------------------------------------------------------ a book that costs nothing
#
# Four chunks over three chapters, ordered so build_index's (chapter_id, start_time) invariant
# holds. Times are chosen so `header()` renders one marker per minute bucket: 0:00, 1:12, 1:32,
# 4:30 — which makes the citation arithmetic in self_check visible rather than incidental.

STUB_CHUNKS = [
    Chunk("the lighthouse stood on black rock", 1, 0.0, 12.0, 6, 0),
    Chunk("the keeper trimmed the wick", 1, 72.0, 84.0, 6, 1),
    Chunk("the ship struck the outer shoal", 2, 92.0, 104.0, 7, 2),
    Chunk("the light was automated in April", 3, 270.0, 282.0, 6, 3),
]

# Unit vectors whose inner product with the query below is 1.0, 0.8, 0.6, 0.4 — strictly
# descending with gaps far wider than float32 error, so hit *order* is unambiguous and no
# assertion has to depend on FAISS tie-breaking.
STUB_VECTORS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.6, 0.0, 0.0],
        [0.6, 0.0, 0.8, 0.0],
        [0.4, 0.0, 0.0, math.sqrt(1 - 0.16)],
    ],
    dtype=np.float32,
)
STUB_QUERY_VECTOR = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class StubEmbedder:
    """Satisfies the two things build_query_graph and faiss_search ask of an Embedder.

    Deliberately not a Mock: `count_tokens` is `len(tokenizer.encode(text))`, and a Mock would
    return a Mock, which context assembly would compare against a token budget and silently
    include everything.
    """

    model_name = "stub-model"

    class tokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return text.split()

    def encode(self, texts):
        return np.repeat(STUB_QUERY_VECTOR[None, :], len(texts), axis=0)


@pytest.fixture(scope="module")
def stub_embedder():
    return StubEmbedder()


@pytest.fixture(scope="module")
def stub_index():
    """In memory only. build_index writes nothing; save_index is what touches disk."""
    return build_index(list(STUB_CHUNKS), STUB_VECTORS, "stub-model")


@pytest.fixture(scope="module")
def stub_provider(stub_index):
    """Never the production provider.

    `Services.index_for` (app/api/deps.py:87) mutates a process-wide LRU cache, reads
    faiss_store/ and, on a miss, calls `rebuild_index()` — which re-embeds every chunk and
    writes a FAISS index to disk. Nothing in this package may go near it.
    """
    return lambda book_id: stub_index


@pytest.fixture(scope="module")
def stub_graph(stub_embedder, stub_provider):
    """The degraded path (NullLLM), over the stub book. No model load, no disk, no network."""
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(stub_embedder, stub_provider)
