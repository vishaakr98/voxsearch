from __future__ import annotations

from pydantic import BaseModel, Field

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.graphs.states import QueryState
from app.nodes.retrieval.query_analysis import DEFAULT_TOP_K
from app.services.llm_service import structured_or_none

SYSTEM_PROMPT = """You rewrite a search query that failed to retrieve useful passages from an
audio transcript.

The search matches on meaning, not keywords, so rewrite to describe the passage that would
contain the answer rather than to rephrase the question.

- If the query was too specific, broaden it: name the kind of event, not the exact detail.
- If it was too vague, add the concrete nouns and actions likely to appear in the passage.
- Keep proper nouns from the original; they are usually the strongest signal.
- Never invent details that were not in the original query.

Return only the rewritten query."""


class RewrittenQuery(BaseModel):
    query: str = Field(description="the rewritten search query")


PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Original question: {query}\nQuery that failed: {previous}"),
    ]
)


def build_prompt(query: str, previous: str) -> str:
    """Both values are template variables: the failed query may itself be a model rewrite."""
    return PROMPT.format_messages(query=query, previous=previous)[-1].text


def make_requery(llm: BaseChatModel):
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

        result = structured_or_none(
            llm,
            RewrittenQuery,
            build_prompt(state["query"], previous),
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
