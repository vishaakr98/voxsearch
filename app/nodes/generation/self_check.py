from __future__ import annotations

import re
from typing import Any, Sequence

from pydantic import BaseModel, Field

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.graphs.states import QueryState
from app.nodes.generation.context_assembly import header
from app.services.llm_service import structured_or_none

CITATION = re.compile(r"\[ch(\d+)\s+(\d+):(\d{2})\]")
SENTENCE = re.compile(r"[^.!?]+[.!?]?")
REFUSAL_MARKERS = (
    "no mention",
    "not mentioned",
    "does not contain",
    "do not contain",
    "is not stated",
    "not in the excerpts",
    "cannot answer",
)

SYSTEM_PROMPT = """You audit an answer against the excerpts it was based on.

Break the answer into its individual factual claims. For each claim, set `support` to the exact
sentence from the excerpts that establishes it, copied word for word. If no excerpt establishes
the claim, leave `support` empty.

Do not judge whether the answer is good. Only extract claims and locate their supporting text.
Copy supporting text verbatim; do not paraphrase it."""


class ClaimCheck(BaseModel):
    claim: str = Field(description="one factual claim made by the answer")
    support: str = Field(default="", description="verbatim excerpt sentence establishing it")


class GroundingReport(BaseModel):
    claims: list[ClaimCheck]


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def citations(answer: str) -> list[tuple[int, float]]:
    """Every citation marker in the answer, as (chapter, seconds)."""
    return [
        (int(chapter), int(minutes) * 60 + int(seconds))
        for chapter, minutes, seconds in CITATION.findall(answer)
    ]


def sentences(answer: str) -> list[str]:
    """Splits into sentences, attaching a trailing citation to the claim it supports.

    "He served thirty-one years. [ch1 0:12]" is one cited claim, but naive splitting on the
    period makes it two fragments — a claim with no citation and a citation with no claim —
    halving the measured coverage of a correctly cited answer.
    """
    parts = [s.strip() for s in SENTENCE.findall(answer) if s.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and not CITATION.sub("", part).strip():
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def check_citations_exist(answer: str, context_chunks: Sequence[dict[str, Any]]) -> list[str]:
    """Flags citation markers that do not correspond to a chunk the model was shown.

    Fully deterministic, and it catches a failure the LLM cannot be trusted to self-report: a
    plausible-looking marker invented to satisfy the instruction to cite.
    """
    shown = {(c["chapter_id"], int(c["start_time"]) // 60) for c in context_chunks}
    invented = []
    for match in CITATION.finditer(answer):
        chapter, minutes = int(match.group(1)), int(match.group(2))
        if (chapter, minutes) not in shown:
            # Report the marker verbatim: rebuilding it from parsed seconds would normalise
            # nonsense like [ch9 9:99] into a different-looking marker the model never wrote.
            invented.append(match.group(0))
    return invented


def check_spoilers(
    answer: str, until_chapter: int, until_time_seconds: float
) -> list[str]:
    """Verifies no citation points past the listener's progress.

    Deterministic. The retrieval filter should make this impossible, so a hit here means either
    a fabricated citation or a filter bug — both worth surfacing rather than trusting.
    """
    breaches = []
    for chapter, seconds in citations(answer):
        if until_chapter and chapter > until_chapter:
            breaches.append(f"cited chapter {chapter} beyond chapter {until_chapter}")
        if until_time_seconds and seconds > until_time_seconds:
            breaches.append(f"cited {seconds}s beyond {until_time_seconds:.0f}s")
    return breaches


def citation_coverage(answer: str) -> float:
    """Fraction of sentences carrying a citation.

    The spec requires ">= 1 citation per answer", which a two-claim answer satisfies with one
    citation while most of it stays unattributed. Coverage measures what presence cannot.
    """
    lines = sentences(answer)
    if not lines:
        return 0.0
    return sum(1 for line in lines if CITATION.search(line)) / len(lines)


def looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def cited_context(answer: str, context_chunks: Sequence[dict[str, Any]], full: str) -> str:
    """The excerpts the answer actually cites, rather than every excerpt it was shown.

    The audit is the second of only two model calls a question costs, and it was being handed the
    whole assembled context — up to ~3,200 tokens — to locate claims that each already name their
    source. Every sentence carries a `[chN M:SS]` marker matching the header of the chunk it came
    from, so the excerpt to check against is known without re-reading the rest.

    This narrows what counts as support: a claim is now grounded by what it cites, not by anything
    anywhere in the context. That is what a citation is supposed to mean, and a claim citing one
    excerpt while being supported by another was previously indistinguishable from a correct one.

    Falls back to the full context when the answer cites nothing, since there is then nothing to
    narrow to and the citation-coverage check will fail the answer independently.
    """
    markers = {match.group(0) for match in CITATION.finditer(answer)}
    if not markers:
        return full
    blocks = [
        f"{header(chunk)} {chunk['text']}"
        for chunk in context_chunks
        if header(chunk) in markers
    ]
    return "\n\n".join(blocks) if blocks else full


PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "Excerpts:\n\n{context}\n\nAnswer:\n\n{answer}")]
)


def build_prompt(answer: str, context: str) -> str:
    """Both are template variables. The answer is model output and the context is transcript
    text, so either could contain a brace that a literal template would misread."""
    return PROMPT.format_messages(context=context, answer=answer)[-1].text


def check_grounding(llm: BaseChatModel, answer: str, context: str) -> tuple[list[str], int]:
    """Extractive grounding check: returns unsupported claims and the number examined.

    The model's job is to *locate* supporting text, not to rule on whether the answer is
    grounded — an 8B model asked for a verdict returns the agreeable one (measured in 07). The
    quote it produces is then verified against the context in code, so an invented support is
    caught rather than believed.
    """
    report = structured_or_none(llm, GroundingReport, build_prompt(answer, context), SYSTEM_PROMPT)
    if report is None or not report.claims:
        return [], 0

    body = normalise(context)
    unsupported = []
    for entry in report.claims:
        support = normalise(entry.support)
        if not support or support not in body or len(support.split()) < 3:
            unsupported.append(entry.claim.strip())
    return unsupported, len(report.claims)


def make_self_check(llm: BaseChatModel, enabled: bool | None = None):
    """Audits the generated answer. Three of four checks need no model at all.

    The spec routes all four checks through the LLM. Citation validity, spoiler compliance and
    citation coverage are all decidable from the answer text and the chunks actually shown, so
    they are computed in code — faster, and reliable in a way self-report is not. Only grounding
    needs the model, and only for extraction.
    """

    def self_check(state: QueryState) -> dict:
        settings = get_settings()
        active = settings.enable_self_check if enabled is None else enabled
        answer = state.get("answer") or ""
        # The fallback answer is a fixed notice plus raw excerpts, not a model claim. Auditing
        # it would fail on citation coverage and trigger retries that cannot succeed, since the
        # model that would fix it is the one that is missing.
        if not active or not answer or state.get("generated") is False:
            return {"self_check_results": {"skipped": True}}

        context_chunks = state.get("context_chunks") or []
        invented = check_citations_exist(answer, context_chunks)
        breaches = check_spoilers(
            answer, state.get("until_chapter", 0), state.get("until_time_seconds", 0.0)
        )
        coverage = citation_coverage(answer)
        refusal = looks_like_refusal(answer)

        unsupported: list[str] = []
        examined = 0
        if not refusal:
            full_context = state.get("assembled_context", "")
            unsupported, examined = check_grounding(
                llm, answer, cited_context(answer, context_chunks, full_context)
            )

        results = {
            "grounded": not unsupported,
            "claims_examined": examined,
            "unsupported_claims": unsupported,
            "citations_valid": not invented,
            "invented_citations": invented,
            "citation_coverage": round(coverage, 2),
            "cited": coverage > 0 or refusal,
            "no_spoilers": not breaches,
            "spoiler_breaches": breaches,
            "refusal": refusal,
        }
        results["passed"] = bool(
            results["grounded"]
            and results["citations_valid"]
            and results["no_spoilers"]
            and (refusal or coverage >= settings.min_citation_coverage)
        )
        return {"self_check_results": results, "check_feedback": describe(results)}

    return self_check


def describe(results: dict) -> str:
    """Feedback the retry passes back to generation, naming what to change."""
    notes = []
    if results["unsupported_claims"]:
        joined = "; ".join(results["unsupported_claims"][:3])
        notes.append(f"These claims are not supported by the excerpts, remove them: {joined}")
    if results["invented_citations"]:
        notes.append(
            f"These citations do not exist: {', '.join(results['invented_citations'])}. "
            "Only cite markers shown in the excerpts."
        )
    if results["spoiler_breaches"]:
        notes.append(f"Do not reference content the listener has not reached: {results['spoiler_breaches'][0]}")
    if not results["refusal"] and results["citation_coverage"] < 1.0:
        notes.append("Add a citation to every sentence that makes a claim.")
    return " ".join(notes)
