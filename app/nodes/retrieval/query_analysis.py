from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.graphs.states import QueryState
from app.services.llm_service import structured_or_none

FACTUAL = "factual"
ANALYTICAL = "analytical"
SUMMARY = "summary"
SPECIFIC = "specific"

NARROW = "narrow"
BROAD = "broad"

# Retrieval breadth per (type, scope). Asserted by the spec rather than measured; these are
# the first constants the evaluation harness should sweep.
TOP_K = {
    (FACTUAL, NARROW): 3,
    (FACTUAL, BROAD): 5,
    (SPECIFIC, NARROW): 5,
    (SPECIFIC, BROAD): 5,
    (ANALYTICAL, NARROW): 8,
    (ANALYTICAL, BROAD): 8,
    (SUMMARY, NARROW): 8,
    (SUMMARY, BROAD): 15,
}
DEFAULT_TOP_K = 5

SUMMARY_PATTERNS = (
    r"\bsummar(y|ise|ize)\b",
    r"\brecap\b",
    r"\boverview\b",
    r"\bso far\b",
)
# "What happened" only asks for a summary when it is aimed at a span of the recording. Aimed at
# an entity — "what happened to the Marianne" — it is a narrow factual question, and
# treating it as a summary inflates top_k fivefold.
AMBIGUOUS_SUMMARY_PATTERNS = (r"\bwhat happen(s|ed)?\b",)
ANALYTICAL_PATTERNS = (
    r"\bwhy\b",
    r"\btheme\b",
    r"\bsignifican(t|ce)\b",
    r"\bcompare\b",
    r"\bmotivation\b",
    r"\bhow does\b",
    r"\bwhat does .* (mean|represent|symbolis|symboliz)",
)
SPECIFIC_PATTERNS = (
    r"\bquote\b",
    r"\bexact(ly)? (words|phrase|line)\b",
    r"\bverbatim\b",
    r"[\"'“].+[\"'”]",
)
BROAD_PATTERNS = (
    r"\bchapter\b",
    r"\bwhole (book|recording|story)\b",
    r"\boverall\b",
    r"\bthroughout\b",
    r"\barc\b",
    r"\bentire\b",
)


def classify_type(query: str) -> str:
    lowered = query.lower()
    if _matches(lowered, SPECIFIC_PATTERNS):
        return SPECIFIC
    if _matches(lowered, SUMMARY_PATTERNS):
        return SUMMARY
    if _matches(lowered, AMBIGUOUS_SUMMARY_PATTERNS) and _matches(lowered, BROAD_PATTERNS):
        return SUMMARY
    if _matches(lowered, ANALYTICAL_PATTERNS):
        return ANALYTICAL
    return FACTUAL


def classify_scope(query: str, query_type: str) -> str:
    lowered = query.lower()
    if _matches(lowered, BROAD_PATTERNS):
        return BROAD
    if query_type in (SUMMARY, ANALYTICAL):
        return BROAD
    return NARROW


def analyse_query(state: QueryState) -> dict:
    """Heuristic stand-in for the LLM analysis node.

    Deliberately rule-based for now: it makes the graph runnable with no model at all, and the
    rules are cheap to compare against the LLM later — if the LLM does not beat regexes on
    a labelled set, it is a paid call per query buying nothing.
    """
    query = state["query"]
    query_type = classify_type(query)
    query_scope = classify_scope(query, query_type)
    return {
        "query_type": query_type,
        "query_scope": query_scope,
        "top_k": TOP_K.get((query_type, query_scope), DEFAULT_TOP_K),
    }


def _matches(lowered: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, lowered) for pattern in patterns)


LLM_SYSTEM_PROMPT = """You classify a question asked about an audio recording, to decide how
widely to search it.

query_type:
- factual: asks for a specific fact, name, number or date
- specific: asks for exact wording — a quote or verbatim line
- analytical: asks why something happened, or about meaning, motive, or themes
- summary: asks what happened over a span of the recording, such as a chapter or the whole book

query_scope:
- narrow: about one moment, scene, or fact
- broad: about a chapter, a whole recording, a character across time, or a theme

The hardest distinction: "what happened to <person or thing>" is factual and narrow, because it
asks about one subject. "What happened in chapter three" is summary and broad, because it asks
about a span. Both begin the same way; the object decides.

Give your reasoning in one short sentence first, then the labels."""


class QueryClassification(BaseModel):
    # `reason` is declared first deliberately: schema-constrained decoding generates fields in
    # declaration order, so reasoning is produced before the labels rather than rationalised
    # after them.
    reason: str = Field(description="one sentence on what the question is asking for")
    query_type: Literal["factual", "analytical", "summary", "specific"]
    query_scope: Literal["narrow", "broad"]


PROMPT = ChatPromptTemplate.from_messages(
    [("system", LLM_SYSTEM_PROMPT), ("human", "Question: {query}")]
)


def build_prompt(query: str) -> str:
    """The question, passed as a template variable — a user may well type a brace."""
    return PROMPT.format_messages(query=query)[-1].text


def make_query_analysis(llm: BaseChatModel | None = None, enabled: bool | None = None):
    """Classifies the query, by LLM if enabled and available, otherwise by rules.

    The rule-based classifier scores 0.92 on the eval set at zero latency, so the LLM version is
    off by default: it has to beat that to be worth ~2.5s per query. The rules also remain the
    fallback, so an unreachable or confused model degrades to a known-good baseline rather than
    to nothing.
    """

    def query_analysis(state: QueryState) -> dict:
        settings = get_settings()
        active = settings.enable_llm_query_analysis if enabled is None else enabled
        if not active or llm is None:
            return analyse_query(state)

        result = structured_or_none(
            llm, QueryClassification, build_prompt(state["query"]), LLM_SYSTEM_PROMPT
        )
        if result is None:
            fallback = analyse_query(state)
            fallback["errors"] = ["llm query analysis unavailable; used rule-based classifier"]
            return fallback

        return {
            "query_type": result.query_type,
            "query_scope": result.query_scope,
            "top_k": TOP_K.get((result.query_type, result.query_scope), DEFAULT_TOP_K),
        }

    return query_analysis
