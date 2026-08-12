from __future__ import annotations

from typing import Any, Sequence

from app.config import get_settings
from app.graphs.states import QueryState


def timestamp(seconds: float) -> str:
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes}:{remainder:02d}"


def header(chunk: dict[str, Any]) -> str:
    """Compact on purpose: `[Chapter 3, 12:45-13:20]` costs ~12 tokens, and 15 chunks would
    spend ~180 tokens of the context window on formatting alone."""
    return f"[ch{chunk['chapter_id']} {timestamp(chunk['start_time'])}]"


def order_chronologically(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(chunks, key=lambda c: (c["chapter_id"], c["start_time"]))


def deduplicate(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drops chunks whose text is already covered by a neighbour.

    Overlap during chunking means adjacent chunks share a tail and a head, so the same
    passage can be retrieved twice under different positions and spend the context budget
    twice.
    """
    kept: list[dict[str, Any]] = []
    for chunk in chunks:
        text = chunk["text"]
        if any(text in other["text"] for other in kept):
            continue
        kept = [other for other in kept if other["text"] not in text]
        kept.append(chunk)
    return kept


def assemble(
    chunks: Sequence[dict[str, Any]], budget_tokens: int, count_tokens
) -> tuple[str, list[dict[str, Any]]]:
    """Formats chunks into a context block, stopping before the budget is exceeded.

    Returns the block and the chunks actually included, so citations and audio references
    describe what the model was really shown rather than what was retrieved.
    """
    lines: list[str] = []
    included: list[dict[str, Any]] = []
    used = 0
    for chunk in deduplicate(order_chronologically(chunks)):
        block = f"{header(chunk)} {chunk['text']}"
        cost = count_tokens(block)
        if included and used + cost > budget_tokens:
            break
        lines.append(block)
        included.append(chunk)
        used += cost
    return "\n\n".join(lines), included


def audio_reference(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "chapter_id": chunk["chapter_id"],
        "start_time": chunk["start_time"],
        "end_time": chunk["end_time"],
        "label": header(chunk),
    }


def make_context_assembly(count_tokens):
    """count_tokens is injected rather than fixed, and it is deliberately an over-estimate.

    MiniLM's WordPiece (30k vocab) fragments English more than the answering model's BPE (~100k),
    so its count is a usable upper bound — trimming early is safe, overflowing is not.

    An exact count is now technically available: `tiktoken` arrives with langchain-openai. It is
    deliberately not used. Switching the estimator changes what gets trimmed, which changes the
    prompt, which voids every measured number in `evaluation/` — so it is a rebaseline with its own
    ablation, not a tidy-up. The budget is also a spend cap, and erring high is the safe direction
    for both correctness and cost.
    """

    def context_assembly(state: QueryState) -> dict:
        settings = get_settings()
        budget = settings.llm_context_tokens - settings.llm_answer_reserve_tokens
        chunks = state.get("relevant_chunks")
        if chunks is None:
            chunks = state.get("retrieved_chunks") or []
        context, included = assemble(chunks, budget, count_tokens)
        return {
            "assembled_context": context,
            "context_chunks": included,
            "audio_references": [audio_reference(chunk) for chunk in included],
        }

    return context_assembly
