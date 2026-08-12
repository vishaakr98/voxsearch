from __future__ import annotations

from typing import Any, Literal, Sequence

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from langchain_core.language_models import BaseChatModel

from app.config import get_settings
from app.graphs.states import QueryState
from app.services.llm_service import structured_or_none

Label = Literal["answers", "context", "tangential", "irrelevant"]

# The spec's rubric, as a lookup rather than a number the model invents. Asking for a
# categorical judgement and deriving the score is more reliable than asking for a float:
# models are poorly calibrated on continuous scales but consistent at picking a label, and
# the mapping stays auditable.
LABEL_SCORES: dict[str, float] = {
    "answers": 0.9,
    "context": 0.6,
    "tangential": 0.2,
    "irrelevant": 0.0,
}

SYSTEM_PROMPT = """You judge whether excerpts from an audio recording help answer a question.

Most excerpts do NOT answer the question. Be strict.

For each numbered excerpt, choose exactly one label:
- answers: contains a sentence that states the answer
- context: does not state the answer but gives directly useful surrounding detail
- tangential: mentions the same people or places but does not bear on the question
- irrelevant: unrelated to the question

If and only if the label is "answers", set `quote` to the exact sentence from that excerpt
which states the answer, copied word for word. If you cannot copy such a sentence, the label
is not "answers".

Sharing words with the question is not answering it. Return one verdict per excerpt."""


class ChunkVerdict(BaseModel):
    index: int = Field(description="the excerpt number being judged")
    label: Label
    quote: str = Field(
        default="", description="exact sentence from the excerpt stating the answer"
    )


class RelevanceVerdicts(BaseModel):
    verdicts: list[ChunkVerdict]


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def verify(verdict: ChunkVerdict, chunk_text: str) -> str:
    """Demotes an unevidenced "answers" verdict.

    An 8B model labels almost everything as answering when asked to judge directly — measured
    on the fixture, chunks with 0.13 cosine similarity were called direct answers. Requiring a
    verbatim quote makes the claim falsifiable: if the sentence is not in the excerpt, the
    verdict was invented and the excerpt is at best tangential.
    """
    if verdict.label != "answers":
        return verdict.label
    quote = normalise(verdict.quote)
    body = normalise(chunk_text)
    if not quote or quote not in body:
        return "tangential"
    # A one- or two-word fragment is filler, not evidence — unless it is the whole excerpt,
    # in which case a genuinely terse answer ("Nine survivors.") should still count.
    if len(quote.split()) < 3 and quote != body:
        return "tangential"
    return "answers"


PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "Question: {query}\n\nExcerpts:\n\n{excerpts}")]
)


def build_prompt(query: str, chunks: Sequence[dict[str, Any]], offset: int) -> str:
    """The numbering is a contract: `verify()` maps a verdict back to a chunk by that number.

    The excerpt block is assembled here and passed as a single template *variable* rather than
    built into the template text. Transcript text is arbitrary, so a chunk containing a brace
    would otherwise be read as a placeholder and raise at render time.
    """
    excerpts = "\n\n".join(
        f"{offset + i}. {chunk['text']}" for i, chunk in enumerate(chunks, start=1)
    )
    return PROMPT.format_messages(query=query, excerpts=excerpts)[-1].text


def score_batch(
    llm: BaseChatModel, query: str, chunks: Sequence[dict[str, Any]], offset: int
) -> dict[int, float] | None:
    """Scores one batch, or returns None if the model's verdicts cannot be trusted.

    A verdict list of the wrong length means the model lost track of the excerpts, which
    makes every score in the batch suspect — partial application would silently drop good
    chunks.
    """
    result = structured_or_none(
        llm, RelevanceVerdicts, build_prompt(query, chunks, offset), SYSTEM_PROMPT
    )
    if result is None:
        return None
    scores = {}
    for verdict in result.verdicts:
        if not offset < verdict.index <= offset + len(chunks):
            continue
        chunk_text = chunks[verdict.index - offset - 1]["text"]
        scores[verdict.index] = LABEL_SCORES[verify(verdict, chunk_text)]
    if len(scores) != len(chunks):
        return None
    return scores


def make_relevance_score(llm: BaseChatModel, enabled: bool | None = None):
    """Re-ranks retrieved chunks with the LLM and drops the weak ones.

    The motivation is real: cosine similarity cannot tell an on-topic non-answer from an
    answer, measured in Phase 1 at 0.577 for a chunk that answered nothing.

    The measured result is that this does not help. Ablating it on the Kessel fixture with
    llama3 8B moved hit@1 from 0.75 to 0.50, MRR from 0.88 to 0.61, and hit@5 from 1.00 to
    0.75 — it discarded the correct chunk in a quarter of questions — while adding 14.4s per
    query. So it is **disabled by default** and kept behind config for re-measurement with a
    different judge model or a larger corpus.

    When disabled, chunks pass through untouched and no model call is made, which keeps the
    graph shape stable so the requery loop still routes on how much was retrieved.

    Fails open. If the model is unavailable or its verdicts are malformed, every chunk is kept
    unscored — losing the answer is worse than keeping some noise.
    """

    def relevance_score(state: QueryState) -> dict:
        settings = get_settings()
        active = settings.enable_reranking if enabled is None else enabled
        chunks = list(state.get("retrieved_chunks") or [])
        if not chunks:
            return {"relevant_chunks": []}
        if not active:
            return {"relevant_chunks": chunks, "dropped_chunks": 0}

        query = state["query"]
        scores: dict[int, float] = {}
        for start in range(0, len(chunks), settings.relevance_batch_size):
            batch = chunks[start : start + settings.relevance_batch_size]
            batch_scores = score_batch(llm, query, batch, offset=start)
            if batch_scores is None:
                return {
                    "relevant_chunks": chunks,
                    "errors": ["relevance scoring unavailable; kept all chunks unscored"],
                }
            scores.update(batch_scores)

        scored = [{**chunk, "relevance": scores[i]} for i, chunk in enumerate(chunks, start=1)]
        kept = [c for c in scored if c["relevance"] >= settings.relevance_threshold]
        kept.sort(key=lambda c: (-c["relevance"], -c["score"]))
        return {"relevant_chunks": kept, "dropped_chunks": len(scored) - len(kept)}

    return relevance_score
