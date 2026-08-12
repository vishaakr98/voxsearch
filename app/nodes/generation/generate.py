from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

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


PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Excerpts:\n\n{assembled_context}\n\nQuestion: {query}\n\n{style}{corrections}"),
    ]
)

# One partial per style, bound once at import. This is what `STYLE` is for: the style line is not
# data the caller supplies, it is a fixed instruction selected by the classifier, so binding it
# into the template is more honest than threading it through every render.
BY_STYLE = {name: PROMPT.partial(style=text, corrections="") for name, text in STYLE.items()}

CORRECTIONS = (
    "\n\nCorrections required: {feedback} "
    "Return only the corrected answer, with no commentary about this instruction."
)


def build_prompt(state: QueryState) -> str:
    """The human message the model is sent, rendered from `PROMPT`.

    Returns a string rather than messages because that is what the fail-open seam takes — a
    decision made deliberately in `llm_service.structured_or_none`, so that a node never has to
    know the provider's message vocabulary.

    Be clear about what templating does and does not buy here. It makes the prompt an inspectable,
    partial-able object with one definition rather than an f-string assembled at each call, which
    is what Phases 6 and 7 need to build on. It does **not** make the prompt its own LangSmith
    run — that would require the template to sit inside the runnable chain (`PROMPT | model`), and
    the chain cannot be the call path while the contract is "never raise, return an empty string".
    Claiming otherwise would be the more flattering description and the wrong one.
    """
    template = BY_STYLE.get(state.get("query_type", "factual"), BY_STYLE["factual"])

    feedback = state.get("check_feedback")
    if feedback and state.get("retry_count"):
        # The closing instruction matters: without it the model narrates the correction
        # ("Note: I did not include...") into the answer the user reads.
        #
        # Passed as a template *variable*, never concatenated into the template text: `feedback`
        # is built by `self_check.describe()` from model output and invented citation markers, so
        # a stray brace in it would otherwise be read as a placeholder.
        template = template.partial(corrections=CORRECTIONS.format(feedback=feedback))

    messages = template.format_messages(
        assembled_context=state.get("assembled_context", ""), query=state["query"]
    )
    return messages[-1].text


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
