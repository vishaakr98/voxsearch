"""The OpenAI provider, exercised without a network or an API key.

Build the real `ChatOpenAI`, then inject a hand-written fake in place of the SDK client it would
have constructed. No mocking library, so the fake's shape documents the wire contract the
production code depends on — and injecting at the SDK level rather than stubbing `ChatOpenAI` is
what keeps the *payload* observable, which is where the strict schema, the judging model and the
temperature policy actually live.
"""

import json
from types import SimpleNamespace

import pytest
from langchain_openai import ChatOpenAI
from openai.lib._pydantic import to_strict_json_schema
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice

import app.services.llm_service as llm_module
from app.nodes.generation.self_check import GroundingReport
from app.nodes.retrieval.query_analysis import QueryClassification
from app.nodes.retrieval.relevance_score import RelevanceVerdicts
from app.nodes.retrieval.requery import RewrittenQuery
from app.services.llm_service import (
    UnavailableChatModel,
    complete_or_empty,
    llm_available,
    strict_json_schema,
    structured_or_none,
)

# --------------------------------------------------------------------- strict schema transform


def test_input_schema_is_not_mutated():
    """model_json_schema() results can be cached and shared, so rewriting one in place would
    corrupt every later call — including Pydantic's own validation, which needs the original."""
    original = RelevanceVerdicts.model_json_schema()
    before = json.dumps(original, sort_keys=True)
    strict_json_schema(original)
    assert json.dumps(original, sort_keys=True) == before


def test_every_object_forbids_extra_properties():
    strict = strict_json_schema(RelevanceVerdicts.model_json_schema())
    assert strict["additionalProperties"] is False
    assert strict["$defs"]["ChunkVerdict"]["additionalProperties"] is False


def test_defaulted_fields_are_promoted_to_required():
    """The reason this transform exists. `ChunkVerdict.quote` and `ClaimCheck.support` default to
    "" so Pydantic omits them from `required`, which strict mode rejects. Promoting them on the
    wire is safe because the Pydantic model still carries the default — the model emits
    `"quote": ""` instead of omitting the key, and validation accepts that identically."""
    verdict = strict_json_schema(RelevanceVerdicts.model_json_schema())["$defs"]["ChunkVerdict"]
    claim = strict_json_schema(GroundingReport.model_json_schema())["$defs"]["ClaimCheck"]

    assert "quote" in verdict["required"]
    assert "support" in claim["required"]


def test_promoted_fields_still_validate_when_empty():
    """The other half of that argument, asserted rather than assumed."""
    parsed = RelevanceVerdicts.model_validate_json(
        '{"verdicts": [{"index": 1, "label": "answers", "quote": ""}]}'
    )
    assert parsed.verdicts[0].quote == ""


def test_property_order_is_preserved():
    """`QueryClassification` declares `reason` first so constrained decoding produces the
    reasoning before the labels rather than rationalising after them. Rebuilding the dict instead
    of editing a copy would silently lose that."""
    strict = strict_json_schema(QueryClassification.model_json_schema())
    assert strict["required"][0] == "reason"
    assert list(strict["properties"])[0] == "reason"


def test_descriptions_and_enums_survive():
    """Descriptions are instruction-bearing — they are part of the prompt — and the enums are what
    constrain the labels to the four types."""
    claim = strict_json_schema(GroundingReport.model_json_schema())["$defs"]["ClaimCheck"]
    assert claim["properties"]["support"]["description"]

    classification = strict_json_schema(QueryClassification.model_json_schema())
    assert classification["properties"]["query_type"]["enum"] == [
        "factual",
        "analytical",
        "summary",
        "specific",
    ]


def test_unsupported_keywords_are_stripped_at_every_depth():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 3, "default": "x"},
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "n": {"type": "integer", "minimum": 0, "default": 1}
            }}},
        },
        "$defs": {"Nested": {"type": "object", "properties": {
            "when": {"type": "string", "format": "date-time", "default": ""}
        }}},
    }
    dumped = json.dumps(strict_json_schema(schema))
    for keyword in ("minLength", "default", "minimum", "format"):
        assert keyword not in dumped, keyword


def test_nested_objects_are_made_strict_through_arrays():
    strict = strict_json_schema(
        {
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": {"type": "object", "properties": {
                    "a": {"type": "string"}
                }}}
            },
        }
    )
    inner = strict["properties"]["rows"]["items"]
    assert inner["additionalProperties"] is False
    assert inner["required"] == ["a"]


def test_a_flat_schema_is_handled():
    strict = strict_json_schema(RewrittenQuery.model_json_schema())
    assert strict["required"] == ["query"]
    assert strict["additionalProperties"] is False


def test_a_schema_without_properties_is_left_alone():
    """Guards against adding `required: []` and `additionalProperties` to a bare string node,
    which strict mode would reject as malformed."""
    assert strict_json_schema({"type": "string"}) == {"type": "string"}


@pytest.mark.parametrize(
    "model", [GroundingReport, RelevanceVerdicts, QueryClassification, RewrittenQuery]
)
def test_all_four_real_schemas_satisfy_strict_mode(model):
    """The invariant that matters: every object node in every schema the pipeline actually sends
    has additionalProperties false and lists all of its properties as required."""

    def check(node):
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for item in node:
                check(item)

    check(strict_json_schema(model.model_json_schema()))




# --------------------------------------------------------------------- the provider

# The fake stands in for the OpenAI SDK client, not for ChatOpenAI. That is deliberate: it is the
# only level at which the *wire payload* is observable, and the payload is what carries the strict
# schema, the judging model and the temperature policy — three things a refactor could quietly
# change while every higher-level assertion still passed.
#
# langchain-openai reaches the SDK by two different paths, and both are stubbed here because the
# split is itself part of the contract: a structured call goes through
# `root_client.chat.completions.with_raw_response.parse`, a plain completion through
# `client.with_raw_response.create`.


class Status(Exception):
    """An error carrying an HTTP status, which is all the provider branches on.

    Deliberately not an SDK exception class: matching on `status_code` keeps openai's exception
    hierarchy out of this module's contract.
    """

    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code


def rejects_temperature() -> Status:
    """The exact 400 a model raises when it accepts only its default temperature."""
    return Status(400, "Unsupported value: 'temperature' does not support 0.0 with this model")


def reply(content="", refusal=None, finish_reason="stop"):
    """A real `ChatCompletion`, so the stub cannot drift from the shape langchain unpacks."""
    message = ChatCompletionMessage(role="assistant", content=content, refusal=refusal)
    choice = Choice(finish_reason=finish_reason, index=0, message=message, logprobs=None)
    return ChatCompletion(
        id="fake", choices=[choice], created=0, model="fake", object="chat.completion"
    )


class _Raw:
    """The `with_raw_response` envelope: langchain calls `.parse()` to unwrap it."""

    def __init__(self, completion):
        self._completion = completion

    def parse(self):
        return self._completion

    @property
    def headers(self):
        return {}


class _WithRaw:
    def __init__(self, outer):
        self._outer = outer

    def parse(self, **payload):
        return self._outer._respond(payload)

    def create(self, **payload):
        return self._outer._respond(payload)


class FakeOpenAI:
    """Records every payload and returns scripted completions."""

    def __init__(self, replies=None, error=None, errors=None):
        self.calls: list[dict] = []
        self._replies = list(replies or [])
        self._errors = list(errors or [])
        self._error = error
        self.with_raw_response = _WithRaw(self)
        self.chat = SimpleNamespace(completions=self)

    def _respond(self, payload):
        self.calls.append(payload)
        if self._errors:
            raise self._errors.pop(0)
        if self._error is not None:
            raise self._error
        return _Raw(self._replies.pop(0) if self._replies else reply(""))


def build(replies=None, error=None, errors=None, temperature=0.0, model="gpt-4o"):
    client = FakeOpenAI(replies=replies, error=error, errors=errors)
    chat = ChatOpenAI(
        model=model,
        api_key="sk-test",
        client=client,
        root_client=client,
        temperature=temperature,
    )
    return chat, client


@pytest.fixture(autouse=True)
def forget_learned_temperatures():
    """The learned-rejection set is module state, so one test's discovery must not leak."""
    llm_module._NO_TEMPERATURE.clear()
    yield
    llm_module._NO_TEMPERATURE.clear()


# ----------------------------------------------------------------- what goes on the wire


def test_the_answer_model_writes_and_the_judge_model_judges():
    """Prose gets the stronger model; labelling a chunk and copying a sentence do not need it."""
    llm, client = build(replies=[reply("An answer."), reply('{"query": "rewritten"}')])
    complete_or_empty(llm, "write something")
    structured_or_none(llm, RewrittenQuery, "rewrite this")

    assert client.calls[0]["model"] == "gpt-4o"
    assert client.calls[1]["model"] == "gpt-4o-mini"


def test_structured_sends_a_strict_schema():
    llm, client = build(replies=[reply('{"claims": []}')])
    structured_or_none(llm, GroundingReport, "audit")

    sent = client.calls[0]["response_format"]["json_schema"]
    assert sent["strict"] is True
    assert sent["name"] == "GroundingReport"
    assert sent["schema"]["additionalProperties"] is False
    assert "support" in sent["schema"]["$defs"]["ClaimCheck"]["required"]


def test_the_schema_on_the_wire_is_our_rewrite_not_the_sdk_default():
    """The one place langchain-openai does *not* replace something we hand-rolled.

    Passing the Pydantic class instead would delegate the rewrite to the SDK's
    `to_strict_json_schema`, which promotes defaulted fields to required exactly as we do but
    leaves `minLength`, `pattern`, `minimum` and `minItems` in the schema — and strict mode rejects
    those. None of today's four schemas carries one, so the two happen to agree; this asserts the
    mechanism rather than the coincidence, because the first constrained field would otherwise be
    rejected by the API with nothing here to catch it.
    """
    llm, client = build(replies=[reply('{"claims": []}')])
    structured_or_none(llm, GroundingReport, "audit")

    ours = strict_json_schema(GroundingReport.model_json_schema())
    # langchain lifts the top-level `title` out to become the `name` beside the schema, which is
    # exactly what the hand-rolled client did with `schema.__name__`.
    assert client.calls[0]["response_format"]["json_schema"]["name"] == ours.pop("title")
    sent = client.calls[0]["response_format"]["json_schema"]["schema"]
    assert sent == ours

    support = "$defs", "ClaimCheck", "properties", "support"
    def dig(schema):
        for key in support:
            schema = schema[key]
        return schema

    assert "default" not in dig(sent), "our rewrite strips it"
    assert "default" in dig(to_strict_json_schema(GroundingReport)), (
        "the SDK's rewrite keeps it — which is why we do not delegate to it"
    )


def test_blocking_calls_send_only_what_is_expected():
    """Instrumentation must not change the wire payload."""
    llm, client = build(replies=[reply("ok")])
    complete_or_empty(llm, "q", system="sys")
    assert set(client.calls[0]) == {"model", "messages", "temperature", "stream"}
    assert client.calls[0]["messages"][0]["role"] == "system"


def test_the_system_and_user_prompts_stay_separate():
    llm, client = build(replies=[reply("ok")])
    complete_or_empty(llm, "the question", system="the instructions")
    assert [(m["role"], m["content"]) for m in client.calls[0]["messages"]] == [
        ("system", "the instructions"),
        ("user", "the question"),
    ]


# ----------------------------------------------------------------- the retry ladder


def test_a_schema_failure_is_resampled_at_a_higher_temperature():
    """Defect #2, and the reason `with_retry` could not have fixed it.

    The old client re-sent byte-identical messages at temperature 0.0, so the second attempt was a
    deterministic replay of the first and could not succeed where it had failed — it only ever
    doubled the bill. The assertion that matters is not that there were two calls but that they
    were *different* calls.
    """
    llm, client = build(replies=[reply('{"wrong": "x"}'), reply('{"query": "second try"}')])
    result = structured_or_none(llm, RewrittenQuery, "q")

    assert result is not None and result.query == "second try"
    assert len(client.calls) == 2
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[1]["temperature"] > 0.0


def test_a_transport_failure_is_not_resampled():
    llm, client = build(error=Status(503))
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


def test_a_refusal_is_not_retried():
    llm, client = build(replies=[reply(refusal="I cannot help with that.")])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


def test_truncated_output_is_not_retried():
    llm, client = build(replies=[reply('{"query": "half', finish_reason="length")])
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert len(client.calls) == 1


def test_failures_never_raise():
    llm, _ = build(error=Status(401))
    assert structured_or_none(llm, RewrittenQuery, "q") is None
    assert complete_or_empty(llm, "q") == ""


# ----------------------------------------------------------------- temperature policy


def test_a_model_rejecting_temperature_is_retried_without_it():
    llm, client = build(errors=[rejects_temperature()], replies=[reply("ok")])
    assert complete_or_empty(llm, "q") == "ok"
    assert len(client.calls) == 2
    assert client.calls[0]["temperature"] == 0.0
    assert "temperature" not in client.calls[1]


def test_the_rejection_is_learned_once_not_paid_for_every_call():
    llm, client = build(errors=[rejects_temperature()], replies=[reply("one"), reply("two")])
    complete_or_empty(llm, "q")
    complete_or_empty(llm, "q")
    # 400, retry, then a second question that already knows better: three calls, not four.
    assert len(client.calls) == 3
    assert "temperature" not in client.calls[2]


def test_an_unrelated_400_is_not_retried():
    llm, client = build(error=Status(400, "context length exceeded"))
    assert complete_or_empty(llm, "q") == ""
    assert len(client.calls) == 1


def test_the_temperature_can_be_switched_off_entirely():
    """The blunt version, for someone who already knows the model will refuse."""
    llm, client = build(temperature=None)
    complete_or_empty(llm, "q")
    assert "temperature" not in client.calls[0]


# --------------------------------------------------------------------- provider selection


def dispatch(monkeypatch, **overrides):
    """Resolves get_llm() against explicit settings, never the developer's .env.

    `_env_file=None` is the pattern test_tracing.py established for exactly this: otherwise whoever
    runs the suite decides the result, and a real key would make these assertions pass or fail based
    on the machine rather than the code.
    """
    from app.config import Settings

    monkeypatch.setattr(llm_module, "get_settings", lambda: Settings(_env_file=None, **overrides))
    return type(llm_module.get_llm()).__name__


def test_openai_is_selected_when_a_key_is_present(monkeypatch):
    assert dispatch(monkeypatch, llm_provider="openai", openai_api_key="sk-x") == "ChatOpenAI"


def test_openai_without_a_key_degrades_rather_than_raising(monkeypatch):
    """Boot must succeed without a key: a missing key is a degraded service, not a failed start.
    Nodes already treat an unavailable model as "no model" and return passages."""
    assert dispatch(monkeypatch, llm_provider="openai", openai_api_key="") == "UnavailableChatModel"


def test_none_is_an_explicit_choice(monkeypatch):
    """What CI and this suite use. Says "no model" without having to unset a key that may be needed
    by something else on the same machine."""
    assert dispatch(monkeypatch, llm_provider="none", openai_api_key="sk-x") == "UnavailableChatModel"


def test_ollama_is_no_longer_a_provider():
    """Rejected loudly at construction rather than quietly returning passages forever.

    The local path is deleted, not retained. A stale `VOXSEARCH_LLM_PROVIDER=ollama` in someone's
    .env must fail the boot with a readable error, not degrade every answer to excerpts.
    """
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="ollama")


def test_an_unknown_provider_is_rejected_at_construction():
    from pydantic import ValidationError

    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="gpt")


# --------------------------------------------------------------------- the degraded model


def test_the_unavailable_model_answers_nothing_without_raising():
    model = UnavailableChatModel()
    assert complete_or_empty(model, "q") == ""
    assert structured_or_none(model, RewrittenQuery, "q") is None
    assert llm_available(model) is False


def test_a_real_model_reports_available():
    llm, _ = build()
    assert llm_available(llm) is True
