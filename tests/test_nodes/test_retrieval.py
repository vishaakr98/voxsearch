import pytest

from app.graphs.states import new_query_state
from app.nodes.retrieval.faiss_search import make_faiss_search
from app.nodes.retrieval.query_analysis import (
    ANALYTICAL,
    BROAD,
    FACTUAL,
    NARROW,
    SPECIFIC,
    SUMMARY,
    TOP_K,
    analyse_query,
)
from app.nodes.retrieval.spoiler_filter import make_spoiler_filter


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Who was the keeper of the lighthouse?", FACTUAL),
        ("How many survivors were there?", FACTUAL),
        ("Summarise chapter two", SUMMARY),
        ("What happened in chapter three?", SUMMARY),
        ("What happened to the Marianne?", FACTUAL),
        ("Why did the keeper leave?", ANALYTICAL),
        ("What is the main theme of the story?", ANALYTICAL),
        ('Find the quote about "the only honest piece of machinery"', SPECIFIC),
    ],
)
def test_query_type_classification(query, expected):
    assert analyse_query(new_query_state(query, "kessel-point"))["query_type"] == expected


def test_chapter_mention_widens_scope():
    narrow = analyse_query(new_query_state("Who was the keeper?", "b"))
    broad = analyse_query(new_query_state("Who was the keeper in chapter one?", "b"))
    assert narrow["query_scope"] == NARROW
    assert broad["query_scope"] == BROAD


def test_analytical_queries_are_broad_by_default():
    assert analyse_query(new_query_state("Why did he leave?", "b"))["query_scope"] == BROAD


def test_what_happened_is_a_summary_only_when_aimed_at_a_span():
    """Regression: bare "what happened" once matched summary, so a narrow factual question
    about one entity retrieved 15 chunks instead of 3."""
    entity = analyse_query(new_query_state("What happened to the Marianne?", "b"))
    span = analyse_query(new_query_state("What happened in chapter two?", "b"))
    assert entity["query_type"] == FACTUAL
    assert entity["top_k"] == TOP_K[(FACTUAL, NARROW)]
    assert span["query_type"] == SUMMARY
    assert span["top_k"] == TOP_K[(SUMMARY, BROAD)]


def test_top_k_follows_type_and_scope():
    factual = analyse_query(new_query_state("Who was the keeper?", "b"))
    summary = analyse_query(new_query_state("Summarise the whole content", "b"))
    assert factual["top_k"] == TOP_K[(FACTUAL, NARROW)]
    assert summary["top_k"] == TOP_K[(SUMMARY, BROAD)]
    assert summary["top_k"] > factual["top_k"]


def test_spoiler_filter_reports_cutoff_and_total(index_provider, kessel_index):
    node = make_spoiler_filter(index_provider)
    update = node(new_query_state("anything", "kessel-point", until_chapter=1))
    assert update["total_chunks"] == len(kessel_index)
    assert 0 < update["permitted_cutoff"] < len(kessel_index)


def test_spoiler_filter_without_progress_permits_everything(index_provider, kessel_index):
    node = make_spoiler_filter(index_provider)
    update = node(new_query_state("anything", "kessel-point"))
    assert update["permitted_cutoff"] == len(kessel_index)
    assert "errors" not in update


def test_spoiler_filter_records_a_warning_when_nothing_is_permitted(embedder):
    from app.nodes.chunking.chunk import Chunk
    from app.services.faiss_service import build_index

    chunks = [Chunk("the keeper trimmed the wick", 1, 10.0, 14.0, 6, 0)]
    index = build_index(chunks, embedder.encode([c.text for c in chunks]), embedder.model_name)

    node = make_spoiler_filter(lambda content_id: index)
    update = node(new_query_state("anything", "late-start", until_time_seconds=5.0))
    assert update["permitted_cutoff"] == 0
    assert update["errors"]


def test_search_returns_serialisable_dicts(embedder, index_provider):
    node = make_faiss_search(embedder, index_provider)
    state = new_query_state("what happened to the ship?", "kessel-point")
    state["top_k"] = 3
    hits = node(state)["retrieved_chunks"]

    assert len(hits) == 3
    for hit in hits:
        assert isinstance(hit, dict)
        assert {"text", "chapter_id", "start_time", "end_time", "score", "position"} <= hit.keys()
        assert all(isinstance(v, (str, int, float)) for v in hit.values())


def test_search_honours_top_k(embedder, index_provider):
    node = make_faiss_search(embedder, index_provider)
    state = new_query_state("the lighthouse", "kessel-point")
    state["top_k"] = 2
    assert len(node(state)["retrieved_chunks"]) == 2


def test_search_applies_the_spoiler_filter(embedder, index_provider):
    node = make_faiss_search(embedder, index_provider)
    state = new_query_state("what happened to the Marianne?", "kessel-point", until_chapter=1)
    state["top_k"] = 5
    hits = node(state)["retrieved_chunks"]
    assert hits
    assert all(hit["chapter_id"] == 1 for hit in hits)


def test_llm_classification_used_when_enabled():
    from app.nodes.retrieval.query_analysis import QueryClassification, make_query_analysis
    from tests.conftest import RecordingFakeChat

    llm = RecordingFakeChat(
        handlers={
            "QueryClassification": QueryClassification(
                reason="asks about a whole chapter", query_type=SUMMARY, query_scope=BROAD
            )
        }
    )
    update = make_query_analysis(llm, enabled=True)(new_query_state("anything at all", "b"))
    assert update["query_type"] == SUMMARY
    assert update["top_k"] == TOP_K[(SUMMARY, BROAD)]


def test_rules_used_when_llm_disabled():
    from app.nodes.retrieval.query_analysis import make_query_analysis
    from tests.conftest import RecordingFakeChat

    llm = RecordingFakeChat()
    update = make_query_analysis(llm, enabled=False)(new_query_state("Who was the keeper?", "b"))
    assert update["query_type"] == FACTUAL
    assert llm.schemas == []


def test_falls_back_to_rules_when_the_model_fails():
    """A confused or unreachable model degrades to a classifier that scores 0.92, not to nothing."""
    from app.nodes.retrieval.query_analysis import make_query_analysis
    from app.services.llm_service import UnavailableChatModel

    update = make_query_analysis(UnavailableChatModel(), enabled=True)(
        new_query_state("Summarise the whole content", "b")
    )
    assert update["query_type"] == SUMMARY
    assert update["errors"]


def test_reason_field_is_declared_before_the_labels():
    """Constrained decoding generates fields in declaration order, so `reason` first yields
    chain-of-thought before the model commits to a label."""
    from app.nodes.retrieval.query_analysis import QueryClassification

    fields = list(QueryClassification.model_fields)
    assert fields.index("reason") < fields.index("query_type")
