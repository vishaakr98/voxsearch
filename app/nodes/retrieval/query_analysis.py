from __future__ import annotations

import re

from app.graphs.states import QueryState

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
# "What happened" only asks for a summary when it is aimed at a span of the book. Aimed at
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
    r"\bwhole (book|story)\b",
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

    Deliberately rule-based for now: it makes the graph runnable without Ollama, and the
    rules are cheap to compare against the LLM later — if the LLM does not beat regexes on
    a labelled set, it is 400ms per query buying nothing.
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
