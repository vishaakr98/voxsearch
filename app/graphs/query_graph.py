from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.state.query_state import QueryState
from app.models.embeddings import Embedder
from app.nodes.generation.context_assembly import make_context_assembly
from app.nodes.generation.generate import make_generate
from app.nodes.generation.self_check import make_self_check
from app.nodes.retrieval.faiss_search import make_faiss_search
from app.nodes.retrieval.query_analysis import make_query_analysis
from app.nodes.retrieval.relevance_score import make_relevance_score
from app.nodes.retrieval.requery import make_requery
from app.nodes.retrieval.spoiler_filter import IndexProvider, make_spoiler_filter
from app.models.llm import LLM, NullLLM
from app.graphs.routing import (
    ACCEPT, DISCLAIM, EMPTY, ENOUGH, FOUND, GIVE_UP, REGENERATE, REQUERY,
    route_on_answer, route_on_context, route_on_retrieval,
)

NO_CONTENT_MESSAGE = (
    "Nothing in the part of this book you have listened to so far covers that. "
    "The answer may appear later on."
)

DISCLAIMER = (
    "Note: this answer could not be fully verified against the recording. "
    "Treat the details as uncertain and check the cited passages."
)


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
    llm: LLM | None = None,
    rerank: bool | None = None,
    self_check: bool | None = None,
    llm_analysis: bool | None = None,
):
    """Compiles the query pipeline.

    Dependencies are captured in closures rather than carried in state, so state stays
    serialisable for checkpointing and each node remains callable on its own in tests.

    Token counting for context assembly borrows the embedding tokenizer as a conservative
    upper bound — see context_assembly for why an estimate is used rather than an exact count.
    """
    llm = llm or NullLLM()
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
        {ACCEPT: END, REGENERATE: "bump_retry", DISCLAIM: "disclaim"},
    )
    graph.add_edge("bump_retry", "generate")
    graph.add_edge("disclaim", END)
    graph.add_edge("no_content", END)

    return graph.compile()
