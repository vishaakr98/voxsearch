"""The LangChain retrieval surface must change nothing about retrieval.

This is the strongest gate available in the migration and also the cheapest: the old path and the
new one are both still callable, so the test compares them directly rather than against a captured
golden. A golden could drift with the fixture; `np.array_equal(old, new)` cannot.

**There is no acceptable delta here.** FAISS scores are unnormalised inner products against
vectors already on disk — a change in the last bits of an embedding does not degrade retrieval
gracefully, it invalidates every index that has been built. So the assertions are exact equality,
not tolerance, everywhere it is possible to be exact.
"""

import numpy as np
import pytest

from app.nodes.retrieval.faiss_search import hit_to_dict
from app.services.langchain_adapters import (
    ContentRetriever,
    VoxEmbeddings,
    doc_to_dict,
    hit_to_document,
)

QUERIES = [
    "Who was the keeper?",
    "What happened to the Marianne?",
    "Summarise the story.",
    "the light",
]


@pytest.fixture
def retriever(kessel_index, embedder):
    return ContentRetriever(index=kessel_index, embeddings=VoxEmbeddings(embedder), top_k=10)


# ------------------------------------------------------------------ embeddings are bit-identical


def test_embed_query_round_trips_float32_without_losing_a_bit(embedder):
    """The whole gate rests on this.

    `Embeddings` is typed to return `list[float]`, so the wrapper must go float32 -> Python float
    -> float32. If that were lossy, every score would shift and no amount of care elsewhere would
    make the vectors match. It is not lossy — a float32 is exactly representable as a Python float
    — but "exactly representable" is a claim worth an assertion rather than a comment.
    """
    direct = embedder.encode([QUERIES[0]])[0]
    through_wrapper = np.asarray(VoxEmbeddings(embedder).embed_query(QUERIES[0]), dtype=np.float32)

    assert np.array_equal(direct, through_wrapper)
    assert direct.tobytes() == through_wrapper.tobytes(), "must be identical to the last bit"


def test_embed_documents_matches_encode(embedder):
    direct = embedder.encode(QUERIES)
    wrapped = np.asarray(VoxEmbeddings(embedder).embed_documents(QUERIES), dtype=np.float32)

    assert np.array_equal(direct, wrapped)


def test_the_wrapper_does_not_re_normalise(embedder):
    """A wrapper that helpfully normalises, or prepends a query instruction, is the classic way
    this goes wrong — and it would look like a small retrieval regression rather than a bug."""
    vector = np.asarray(VoxEmbeddings(embedder).embed_query(QUERIES[0]), dtype=np.float32)
    assert np.isclose(float(np.linalg.norm(vector)), 1.0, atol=1e-6), (
        "Embedder already normalises; a second pass would be a no-op here but not on a "
        "non-normalising embedder, so this pins where normalisation happens"
    )


# ------------------------------------------------------------------ retrieval is identical


@pytest.mark.parametrize("query", QUERIES)
def test_the_retriever_returns_exactly_what_the_index_returns(query, retriever, kessel_index, embedder):
    direct = kessel_index.search(embedder.encode([query])[0], top_k=10)
    documents = retriever.invoke(query)

    assert [(hit.position, hit.score) for hit in direct] == [
        (doc.metadata["position"], doc.metadata["score"]) for doc in documents
    ]


@pytest.mark.parametrize("query", QUERIES)
def test_doc_to_dict_matches_hit_to_dict_key_for_key(query, retriever, kessel_index, embedder):
    """The node's output shape is what the rest of the graph reads, so the two mappings must agree
    on every key, not merely on the ones a given test happens to look at."""
    direct = kessel_index.search(embedder.encode([query])[0], top_k=10)
    documents = retriever.invoke(query)

    assert [hit_to_dict(hit) for hit in direct] == [doc_to_dict(doc) for doc in documents]


def test_the_document_carries_position(retriever):
    """`position` is the index-order identity the spoiler postcondition re-checks against. Losing
    it would make the guard silently unable to do its job."""
    for document in retriever.invoke(QUERIES[0]):
        assert isinstance(document.metadata["position"], int)


# ------------------------------------------------------------------ the spoiler bounds still bind


@pytest.mark.parametrize(
    "until_chapter,until_time_seconds",
    [(1, 0.0), (2, 0.0), (0, 30.0), (0, 120.0), (1, 30.0), (0, 0.0)],
)
def test_the_cutoffs_reach_the_index(until_chapter, until_time_seconds, retriever, kessel_index, embedder):
    """The kwargs are declared per-call, and LangChain core drops unknown kwargs silently — so
    "the bounds arrived" is exactly the thing that could rot without anyone noticing."""
    direct = kessel_index.search(
        embedder.encode([QUERIES[1]])[0],
        top_k=10,
        until_chapter=until_chapter,
        until_time_seconds=until_time_seconds,
    )
    documents = retriever.invoke(
        QUERIES[1], until_chapter=until_chapter, until_time_seconds=until_time_seconds
    )

    assert [hit.position for hit in direct] == [d.metadata["position"] for d in documents]


def test_a_cutoff_actually_narrows_the_result(retriever):
    """Guards against the above passing because both sides are equally broken."""
    everything = retriever.invoke(QUERIES[1])
    chapter_one = retriever.invoke(QUERIES[1], until_chapter=1)

    assert len(chapter_one) < len(everything)
    assert all(d.metadata["chapter_id"] == 1 for d in chapter_one)


def test_hit_to_document_keeps_the_text_as_page_content(kessel_index, embedder):
    hit = kessel_index.search(embedder.encode([QUERIES[0]])[0], top_k=1)[0]
    document = hit_to_document(hit)

    assert document.page_content == hit.chunk.text
    assert "text" not in document.metadata, "the text lives in page_content, not twice"
