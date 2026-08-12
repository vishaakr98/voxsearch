from app.graphs.states import new_query_state
from app.nodes.retrieval.requery import RewrittenQuery, make_requery
from app.services.llm_service import UnavailableChatModel
from tests.conftest import RecordingFakeChat


def rewriter(text):
    return RecordingFakeChat(handlers={"RewrittenQuery": RewrittenQuery(query=text)})


def base_state():
    state = new_query_state("what happened to the Marianne?", "b")
    state["top_k"] = 3
    return state


def test_rewrite_goes_to_search_query_not_query():
    """The generator must answer the user's question, not the rewrite. Overwriting `query`
    would silently replace what the user asked."""
    update = make_requery(rewriter("shipwreck storm outer shoal"))(base_state())
    assert update["search_query"] == "shipwreck storm outer shoal"
    assert "query" not in update


def test_requery_count_increments():
    state = base_state()
    assert make_requery(rewriter("x"))(state)["requery_count"] == 1
    state["requery_count"] = 1
    assert make_requery(rewriter("x"))(state)["requery_count"] == 2


def test_top_k_widens_on_retry():
    update = make_requery(rewriter("x"))(base_state())
    assert update["top_k"] == 8


def test_history_accumulates_each_rewrite():
    update = make_requery(rewriter("second attempt"))(base_state())
    assert update["requery_history"] == ["second attempt"]


def test_second_rewrite_builds_on_the_previous_search_query():
    llm = rewriter("third")
    state = base_state()
    state["search_query"] = "second"
    make_requery(llm)(state)
    assert "Query that failed: second" in llm.prompts[0]
    assert "Original question: what happened to the Marianne?" in llm.prompts[0]


def test_falls_back_to_the_previous_query_when_rewriting_is_unavailable():
    """Still worth retrying: top_k is wider, so the same query may surface more."""
    state = base_state()
    update = make_requery(UnavailableChatModel())(state)
    assert update["search_query"] == "what happened to the Marianne?"
    assert update["top_k"] == 8
    assert update["errors"]


def test_blank_rewrite_is_treated_as_a_failure():
    update = make_requery(rewriter("   "))(base_state())
    assert update["search_query"] == "what happened to the Marianne?"
