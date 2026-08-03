from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graphs.states import QueryState
from app.nodes.embedding.embed import Embedder
from app.nodes.generation.context_assembly import make_context_assembly
from app.nodes.generation.generate import make_generate
from app.nodes.retrieval.faiss_search import make_faiss_search
from app.nodes.retrieval.query_analysis import analyse_query
from app.nodes.retrieval.relevance_score import make_relevance_score
from app.nodes.retrieval.requery import make_requery
from app.nodes.retrieval.spoiler_filter import IndexProvider, make_spoiler_filter
from app.services.llm_service import LLM, NullLLM

NO_CONTENT_MESSAGE = (
    "Nothing in the part of this book you have listened to so far covers that. "
    "The answer may appear later on."
)

FOUND = "found"
EMPTY = "empty"
ENOUGH = "enough"
REQUERY = "requery"
GIVE_UP = "give_up"


def route_on_retrieval(state: QueryState) -> str:
    return FOUND if state.get("retrieved_chunks") else EMPTY


def route_on_context(state: QueryState) -> str:
    """Decides whether to answer, search again, or admit defeat.

    Retry budget is checked before the chunk count so an exhausted loop always terminates;
    LangGraph's recursion_limit would otherwise raise, which is a crash rather than a
    degraded answer.
    """
    settings = get_settings()
    relevant = state.get("relevant_chunks") or []
    if len(relevant) >= settings.min_relevant_chunks:
        return ENOUGH
    if state.get("requery_count", 0) < settings.max_requeries:
        return REQUERY
    return ENOUGH if relevant else GIVE_UP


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
):
    """Compiles the query pipeline.

    Dependencies are captured in closures rather than carried in state, so state stays
    serialisable for checkpointing and each node remains callable on its own in tests.

    Token counting for context assembly borrows the embedding tokenizer as a conservative
    upper bound — see context_assembly for why an exact Llama count is not available.
    """
    llm = llm or NullLLM()
    count_tokens = lambda text: len(embedder.tokenizer.encode(text, add_special_tokens=False))

    graph = StateGraph(QueryState)

    graph.add_node("analyse_query", analyse_query)
    graph.add_node("spoiler_filter", make_spoiler_filter(index_provider))
    graph.add_node("faiss_search", make_faiss_search(embedder, index_provider))
    graph.add_node("score_relevance", make_relevance_score(llm, enabled=rerank))
    graph.add_node("requery", make_requery(llm))
    graph.add_node("context_assembly", make_context_assembly(count_tokens))
    graph.add_node("generate", make_generate(llm))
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
    graph.add_edge("generate", END)
    graph.add_edge("no_content", END)

    return graph.compile()
