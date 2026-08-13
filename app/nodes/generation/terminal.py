from __future__ import annotations

from app.state.query_state import QueryState

NO_CONTENT_MESSAGE = (
    "Nothing in the part of this book you have listened to so far covers that. "
    "The answer may appear later on."
)

DISCLAIMER = (
    "Note: this answer could not be fully verified against the recording. "
    "Treat the details as uncertain and check the cited passages."
)


def bump_retry(state: QueryState) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1}


def disclaim(state: QueryState) -> dict:
    """Ships the best available answer, flagged.

    Refusing outright after two failed attempts would discard a partly-correct answer; asserting
    it unqualified would misrepresent its reliability.
    """
    return {
        "answer": f"{state.get('answer', '')}\n\n{DISCLAIMER}",
        "errors": ["answer failed self-check after retries; returned with a disclaimer"],
    }


def no_content(state: QueryState) -> dict:
    """Terminal branch for a question the permitted region cannot answer.

    The message is fixed rather than generated: with no chunks there is nothing to ground a
    generated answer in, and inventing one is precisely the failure the pipeline exists to
    avoid.
    """
    return {"answer": NO_CONTENT_MESSAGE, "audio_references": []}
