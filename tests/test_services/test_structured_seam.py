"""The `structured_or_none` contract, pinned independently of the provider beneath it.

These are characterization tests in the strict sense: they pin behaviour that exists today so a
later change has to be a decision rather than an accident. The behaviour being pinned is the
fail-open contract every LLM node depends on — `structured_or_none` returns None instead of
raising, and it retries exactly the failures a resample could plausibly fix.

Why a separate file from test_openai_llm.py, which already covers most of these against
`OpenAILLM.structured` directly: Phase 2 replaces that method with a LangChain chain. Tests bound
to the concrete class go with it. Tests written against the seam are the ones that survive to say
whether the replacement kept the contract, and the retry *counts* are the load-bearing part —
LangChain's `with_retry()` would re-send a byte-identical request at temperature 0.0, so a
migration that "still passes" while retrying a refusal has quietly started paying twice for the
same answer.

The fake client and its helpers are imported rather than rebuilt so there is one description of
OpenAI's wire shape in the suite, not two that can drift.
"""

from app.nodes.retrieval.query_analysis import QueryClassification
from app.nodes.retrieval.requery import RewrittenQuery
from app.services.llm_service import structured_or_none
from tests.test_services.test_openai_llm import build, reply

# Parses as JSON, fails the schema: `query` is required and absent. Distinct from malformed JSON,
# and the distinction matters — this is the case a resample can actually fix.
PARSES_BUT_INVALID = '{"wrong_field": "x"}'
VALID = '{"query": "second try"}'


# ------------------------------------------------------------------ retried: a resample may help


def test_output_that_parses_but_fails_the_schema_is_retried():
    """The gap the plan called out: malformed JSON was covered, a schema violation was not.

    These fail on different lines — `json.JSONDecodeError` against `ValidationError` — and only
    the combined `except` makes them behave alike. A refactor that catches one and not the other
    turns a retryable failure into a silent None, which reads as "the model had nothing to say".
    """
    llm, client = build(replies=[reply(PARSES_BUT_INVALID), reply(PARSES_BUT_INVALID)])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 2


def test_a_retry_after_a_schema_failure_can_succeed():
    """The reason the retry exists at all, rather than being pure cost."""
    llm, client = build(replies=[reply(PARSES_BUT_INVALID), reply(VALID)])
    result = structured_or_none(llm, RewrittenQuery, "q")
    assert result is not None and result.query == "second try"
    assert len(client.calls) == 2


def test_malformed_json_is_retried_once_and_then_gives_up():
    llm, client = build(replies=[reply("not json"), reply("still not json")])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 2


# -------------------------------------------------- not retried: a resample cannot help, and bills


def test_a_transport_failure_returns_none_on_the_first_call():
    """The other gap: `test_failures_never_raise` pins the None but not the call count, and the
    count is the whole guard. A retry here re-sends a request to a client that just failed, which
    is the one case where the second attempt is guaranteed to be wasted."""
    llm, client = build(error=RuntimeError("connection reset"))
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


def test_a_refusal_is_not_retried():
    """A refusal is a decision, not a parse failure. The model will refuse again."""
    llm, client = build(replies=[reply(refusal="I cannot help with that.")])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


def test_truncated_output_is_not_retried():
    """Truncated JSON raises the same error as malformed JSON and so looks retryable, but the
    retry hits the same token limit. Named separately so the diagnosis stays "the answer did not
    fit" rather than "the model is bad at JSON"."""
    llm, client = build(replies=[reply('{"query": "half', finish_reason="length")])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


# ------------------------------------------------------------------------------ what goes on the wire


def test_the_seam_sends_a_strict_schema():
    """Strict mode is what makes the *shape* of the reply guaranteed rather than hoped for.

    Pinned at the seam because Phase 2's `with_structured_output` has a `method=` argument whose
    default may be tool calling — a different and non-strict mechanism. That would be a behaviour
    change wearing a refactor's clothes, and this assertion is what catches it.
    """
    llm, client = build(replies=[reply(VALID)])
    structured_or_none(llm, RewrittenQuery, "rewrite this")

    sent = client.calls[0]["response_format"]["json_schema"]
    assert sent["strict"] is True
    assert sent["name"] == "RewrittenQuery"
    assert sent["schema"]["additionalProperties"] is False


def test_the_system_prompt_and_user_prompt_stay_separate():
    """The role split is part of the prompt contract. Concatenating them into one user message
    renders differently to the model, and every measured number assumes today's rendering."""
    llm, client = build(replies=[reply('{"reason": "r", "query_type": "factual", "query_scope": "narrow"}')])
    structured_or_none(llm, QueryClassification, "Question: who?", "You classify questions.")

    roles = [(m["role"], m["content"]) for m in client.calls[0]["messages"]]
    assert roles == [("system", "You classify questions."), ("user", "Question: who?")]


# -------------------------------------------------------------------------------- the seam's purpose


def test_no_node_calls_structured_directly():
    """The seam is only worth having if everything goes through it.

    Phase 2 rewrites `structured_or_none`'s body to a LangChain chain whose failure mode is an
    exception rather than None. Any node still calling `llm.structured()` would keep the old
    contract silently and diverge — and the divergence would surface as a 500 on a degraded path,
    which is exactly the path nobody exercises by hand. Asserted here rather than trusted, in the
    same spirit as `assert_retrieval_order`.
    """
    import pathlib

    nodes = pathlib.Path(__file__).resolve().parents[2] / "app" / "nodes"
    offenders = [
        path.relative_to(nodes.parent.parent).as_posix()
        for path in nodes.rglob("*.py")
        if ".structured(" in path.read_text()
    ]
    assert offenders == [], f"these call the provider directly instead of the seam: {offenders}"
