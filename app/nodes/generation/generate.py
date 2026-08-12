from __future__ import annotations

from app.graphs.states import QueryState
from app.nodes.generation.context_assembly import header
from app.services.llm_service import complete_or_empty

SYSTEM_PROMPT = """You answer questions about audio content using only the excerpts provided.

Rules:
- Use only information present in the excerpts. Never add outside knowledge.
- Cite the excerpt marker, for example [ch2 1:32], after each claim you make.
- If the excerpts do not contain the answer, say exactly that and stop.
- Do not speculate about what happens later in the recording.
- Be concise and answer the question that was asked."""

STYLE = {
    "factual": "Answer directly in one or two sentences, then cite.",
    "specific": "Quote the relevant text verbatim, then cite.",
    "analytical": "Explain the reasoning in a short paragraph, citing each supporting excerpt.",
    "summary": "Give a brief structured overview in chronological order, citing as you go.",
}

UNAVAILABLE_NOTICE = (
    "The language model is unavailable, so no answer was generated. "
    "The most relevant excerpts are listed below."
)


def build_prompt(state: QueryState) -> str:
    style = STYLE.get(state.get("query_type", "factual"), STYLE["factual"])
    parts = [
        f"Excerpts:\n\n{state.get('assembled_context', '')}",
        f"Question: {state['query']}",
        style,
    ]
    feedback = state.get("check_feedback")
    if feedback and state.get("retry_count"):
        # The closing instruction matters: without it the model narrates the correction
        # ("Note: I did not include...") into the answer the user reads.
        parts.append(
            f"Corrections required: {feedback} "
            "Return only the corrected answer, with no commentary about this instruction."
        )
    return "\n\n".join(parts)


def fallback_answer(state: QueryState) -> str:
    """Degrades to the retrieved excerpts rather than failing the request.

    A retrieval engine that returns passages is still useful; a 500 is not.
    """
    chunks = state.get("context_chunks") or state.get("retrieved_chunks") or []
    lines = [f"{header(chunk)} {chunk['text']}" for chunk in chunks[:3]]
    return "\n\n".join([UNAVAILABLE_NOTICE, *lines])


def make_generate(llm):
    def generate(state: QueryState) -> dict:
        if not state.get("assembled_context"):
            return {
                "answer": fallback_answer(state),
                "generated": False,
                "errors": ["no context was assembled; returned excerpts instead"],
            }

        answer = complete_or_empty(llm, build_prompt(state), system=SYSTEM_PROMPT)
        if not answer:
            return {
                "answer": fallback_answer(state),
                "generated": False,
                "errors": ["generation unavailable; returned excerpts instead"],
            }
        return {"answer": answer, "generated": True}

    return generate
