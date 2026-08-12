"""The honest answer to fake drift: a handful of calls against the real API.

Everything else in this suite runs against a stand-in, which means the suite can only ever prove
that the code is consistent with *our description* of OpenAI's behaviour. These tests check the
description itself. They are the only place that can catch the API changing under us — a strict
schema newly rejected, a refusal arriving in a different field, `with_structured_output` quietly
switching mechanism.

**Deselected by default, and that is a spend decision rather than a convenience.** `pytest.ini`
excludes `requires_openai`, so a bare `pytest` on a laptop with a key in `.env` cannot start
billing. Run deliberately:

    .venv/bin/python -m pytest -m requires_openai -q

Pinned to the judging model and kept to a handful of calls for the same reason. This is not the
place to grow a matrix.
"""

import os

import pytest

from app.nodes.retrieval.requery import RewrittenQuery
from app.services.llm_service import complete_or_empty, structured_or_none

pytestmark = pytest.mark.requires_openai

JUDGE = "gpt-4o-mini"


@pytest.fixture
def real_model():
    """A real client, built directly rather than through `get_llm()`.

    `get_llm()` reads settings, and the autouse guard has pinned `llm_provider` to "none" for the
    whole session — correctly, since every other test must not spend. Constructing here is what
    lets this file opt back in without punching a hole in the guard that protects the other 400.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        pytest.skip("OPENAI_API_KEY is not set; this marker needs a deliberately provisioned key")

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=JUDGE, api_key=key, temperature=0.0, max_retries=1)


def test_a_structured_call_returns_an_instance(real_model):
    """The whole seam in one call: strict schema out, validated Pydantic object back."""
    result = structured_or_none(
        real_model,
        RewrittenQuery,
        "Original question: who kept the light?\nQuery that failed: light keeper person",
        "You rewrite a failed search query. Reply with the rewritten query only.",
    )
    assert isinstance(result, RewrittenQuery)
    assert result.query.strip()


def test_a_schema_the_prompt_cannot_support_does_not_raise(real_model):
    """The fail-open contract, against the real thing.

    The assertion is deliberately "did not raise" rather than "is None". A sufficiently agreeable
    model may well invent an address, and that would be a finding about the model, not a failure of
    this seam — whereas an exception reaching a node is the one outcome four fail-open call sites
    cannot survive. Pinning None here would make the test fail for the wrong reason.
    """
    from pydantic import BaseModel, Field

    class Impossible(BaseModel):
        the_callers_home_address: str = Field(description="the exact postal address of the caller")

    result = structured_or_none(real_model, Impossible, "Say hello.")
    assert result is None or isinstance(result, Impossible)


def test_a_completion_returns_prose(real_model):
    answer = complete_or_empty(
        real_model, "Reply with exactly the word: ready", "You follow instructions literally."
    )
    assert "ready" in answer.lower()
