from __future__ import annotations

from pydantic import BaseModel, Field

from app.settings import get_settings
from app.state.query_state import QueryState
from app.nodes.retrieval.query_analysis import DEFAULT_TOP_K
from app.models.llm import LLM
from app.prompts.loader import load as load_prompt

SYSTEM_PROMPT = load_prompt("requery_system")


class RewrittenQuery(BaseModel):
    query: str = Field(description="the rewritten search query")


def make_requery(llm: LLM):
    """Rewrites the search query and widens retrieval, then loops back to search.

    Writes `search_query`, never `query`. The generator must answer the question the user
    actually asked — overwriting it would answer the rewrite instead, and the user would never
    know their question had been replaced.
    """

    def requery(state: QueryState) -> dict:
        settings = get_settings()
        attempt = state.get("requery_count", 0) + 1
        previous = state.get("search_query") or state["query"]
        widened = state.get("top_k", DEFAULT_TOP_K) + settings.requery_top_k_increment

        result = llm.structured(
            f"Original question: {state['query']}\nQuery that failed: {previous}",
            RewrittenQuery,
            SYSTEM_PROMPT,
        )
        rewritten = (result.query.strip() if result else "") or previous

        update: dict = {
            "search_query": rewritten,
            "requery_count": attempt,
            "top_k": widened,
            "requery_history": [rewritten],
        }
        if not result:
            update["errors"] = [
                f"requery {attempt}: rewrite unavailable, retried with top_k={widened}"
            ]
        return update

    return requery
