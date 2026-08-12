from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graphs.states import QueryState
from app.nodes.embedding.embed import Embedder
from app.nodes.generation.context_assembly import make_context_assembly
from app.nodes.generation.generate import make_generate
from app.nodes.generation.self_check import make_self_check
from app.nodes.retrieval.faiss_search import make_faiss_search
from app.nodes.retrieval.query_analysis import make_query_analysis
from app.nodes.retrieval.relevance_score import make_relevance_score
from app.nodes.retrieval.requery import make_requery
from app.nodes.retrieval.spoiler_filter import IndexProvider, make_spoiler_filter
from app.services.faiss_service import assert_within_permitted_region
from langchain_core.language_models import BaseChatModel

from app.services.llm_service import UnavailableChatModel

NO_CONTENT_MESSAGE = (
    "Nothing in the part of this recording you have listened to so far covers that. "
    "The answer may appear later on."
)

FOUND = "found"
EMPTY = "empty"
ENOUGH = "enough"
REQUERY = "requery"
GIVE_UP = "give_up"
ACCEPT = "accept"
REGENERATE = "regenerate"
DISCLAIM = "disclaim"

DISCLAIMER = (
    "Note: this answer could not be fully verified against the recording. "
    "Treat the details as uncertain and check the cited passages."
)


def route_on_retrieval(state: QueryState) -> str:
    return FOUND if state.get("retrieved_chunks") else EMPTY


def route_on_context(state: QueryState) -> str:
    """Decides whether to answer, search again, or admit defeat.

    Retry budget is checked before the chunk count so an exhausted loop always terminates.

    Not because LangGraph would otherwise stop it: `recursion_limit` defaults to 10007, so the
    framework's own ceiling is nowhere near a loop this shape reaches. What it actually bounds is
    wall clock and spend — every requery costs one LLM call plus one search, billed per question
    against a hosted API — and a listener waiting on an answer that is quietly searching for the
    ninth time. The budget is the design; the recursion limit is not a backstop worth relying on.

    A requery is also skipped when retrieval already returned everything the listener is allowed
    to see: rewriting the query cannot surface a chunk that does not exist. Without this, a
    listener early in a recording burns two rewrites on a region holding fewer chunks than
    min_relevant_chunks — measured against a one-chunk chapter, where top_k climbed to 13 for
    nothing.
    """
    settings = get_settings()
    relevant = state.get("relevant_chunks") or []
    if len(relevant) >= settings.min_relevant_chunks:
        return ENOUGH

    retrieved = len(state.get("retrieved_chunks") or [])
    permitted = state.get("permitted_cutoff", 0)
    exhausted_corpus = permitted > 0 and retrieved >= permitted

    if not exhausted_corpus and state.get("requery_count", 0) < settings.max_requeries:
        return REQUERY
    return ENOUGH if relevant else GIVE_UP


def route_on_answer(state: QueryState) -> str:
    """Accepts, regenerates, or ships with a disclaimer.

    Retries loop back to `generate` rather than to query analysis as the spec suggests: the
    failures this check finds (unsupported claims, invented citations, thin citation coverage)
    are generation faults, and regenerating costs one LLM call where re-running the pipeline
    costs four. Retrieval was not the problem.
    """
    settings = get_settings()
    results = state.get("self_check_results") or {}
    if results.get("skipped") or results.get("passed"):
        return ACCEPT
    if state.get("retry_count", 0) < settings.max_answer_retries:
        return REGENERATE
    return DISCLAIM


def bump_retry(state: QueryState) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1}


def disclaim(state: QueryState) -> dict:
    """Ships the best available answer, flagged.

    Refusing outright after two failed attempts would discard a partly-correct answer; asserting
    it unqualified would misrepresent its reliability.
    """
    return {
        "answer": f"{state.get('answer', '')}\n\n{DISCLAIMER}",
        "errors": ["answer failed self-check after retries; returned with a disclaimer"],
    }


def make_spoiler_postcondition(index_provider: IndexProvider):
    """Re-checks the spoiler guarantee against the index, immediately before an answer ships.

    The filter itself is enforced inside `BookIndex.search`, which is the only place that may
    compute the permitted region. This node does not re-implement that rule — it asks the index
    whether each chunk that actually reached the answer was permitted, so a bug anywhere between
    the search and the response is caught by the component that defines the truth.

    It is deliberately redundant with a filter that is already believed correct. The spoiler
    guarantee is the product's headline promise and its failure is silent: a leaked chunk looks
    exactly like a correct answer, and the only person who can detect it is the listener it was
    spoiled for. Cheap redundancy is the right trade against a failure nobody else will report.

    Placed on the answering branches only. `no_content` returns a fixed string with no chunks
    behind it, so there is nothing there to check.
    """

    def spoiler_postcondition(state: QueryState) -> dict:
        assert_within_permitted_region(
            index_provider(state["content_id"]),
            state.get("context_chunks") or [],
            until_chapter=state.get("until_chapter", 0),
            until_time_seconds=state.get("until_time_seconds", 0.0),
        )
        return {}

    return spoiler_postcondition


def no_content(state: QueryState) -> dict:
    """Terminal branch for a question the permitted region cannot answer.

    The message is fixed rather than generated: with no chunks there is nothing to ground a
    generated answer in, and inventing one is precisely the failure the pipeline exists to
    avoid.
    """
    return {"answer": NO_CONTENT_MESSAGE, "audio_references": []}


def build_query_graph(
    embedder: Embedder,
    index_provider: IndexProvider,
    llm: BaseChatModel | None = None,
    rerank: bool | None = None,
    self_check: bool | None = None,
    llm_analysis: bool | None = None,
    checkpointer=None,
):
    """Compiles the query pipeline.

    Dependencies are captured in closures rather than carried in state, so state stays
    serialisable for checkpointing and each node remains callable on its own in tests.

    Token counting for context assembly borrows the embedding tokenizer as a conservative
    upper bound — see context_assembly for why an exact count is not used.
    """
    llm = llm or UnavailableChatModel()
    count_tokens = lambda text: len(embedder.tokenizer.encode(text, add_special_tokens=False))

    graph = StateGraph(QueryState)

    graph.add_node("analyse_query", make_query_analysis(llm, enabled=llm_analysis))
    graph.add_node("spoiler_filter", make_spoiler_filter(index_provider))
    graph.add_node("faiss_search", make_faiss_search(embedder, index_provider))
    graph.add_node("score_relevance", make_relevance_score(llm, enabled=rerank))
    graph.add_node("requery", make_requery(llm))
    graph.add_node("context_assembly", make_context_assembly(count_tokens))
    graph.add_node("generate", make_generate(llm))
    graph.add_node("self_check", make_self_check(llm, enabled=self_check))
    graph.add_node("bump_retry", bump_retry)
    graph.add_node("disclaim", disclaim)
    graph.add_node("spoiler_postcondition", make_spoiler_postcondition(index_provider))
    graph.add_node("no_content", no_content)

    graph.add_edge(START, "analyse_query")
    graph.add_edge("analyse_query", "spoiler_filter")
    graph.add_edge("spoiler_filter", "faiss_search")
    graph.add_conditional_edges(
        "faiss_search", route_on_retrieval, {FOUND: "score_relevance", EMPTY: "no_content"}
    )
    graph.add_conditional_edges(
        "score_relevance",
        route_on_context,
        {ENOUGH: "context_assembly", REQUERY: "requery", GIVE_UP: "no_content"},
    )
    graph.add_edge("requery", "faiss_search")
    graph.add_edge("context_assembly", "generate")
    graph.add_edge("generate", "self_check")
    graph.add_conditional_edges(
        "self_check",
        route_on_answer,
        {ACCEPT: "spoiler_postcondition", REGENERATE: "bump_retry", DISCLAIM: "disclaim"},
    )
    graph.add_edge("bump_retry", "generate")
    # Both answering branches pass the postcondition; a disclaimed answer still carries excerpts
    # and so can still leak. `no_content` goes straight to END because it has no chunks behind it.
    graph.add_edge("disclaim", "spoiler_postcondition")
    graph.add_edge("spoiler_postcondition", END)
    graph.add_edge("no_content", END)

    # **The None default is load-bearing.** A checkpointer makes `thread_id` mandatory — a bare
    # `invoke(state)` raises — and ~20 tests plus three conftest fixtures call this graph bare.
    # Only `deps.py` passes a saver, and only `routes.py` passes a thread_id.
    return graph.compile(checkpointer=checkpointer)
