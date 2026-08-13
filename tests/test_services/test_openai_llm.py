"""The OpenAI provider, exercised without a network or an API key.

The convention throughout: build the real object, then hand it a hand-written fake client that
records what it was asked. No mocking library, so the fake's shape documents the wire contract the
production code depends on, and a change to that contract shows up here as a change to the fake.
"""

import json

import pytest

from app.nodes.generation.self_check import GroundingReport
from app.nodes.retrieval.query_analysis import QueryClassification
from app.nodes.retrieval.relevance_score import RelevanceVerdicts
from app.nodes.retrieval.requery import RewrittenQuery
from app.services.llm_service import strict_json_schema

# --------------------------------------------------------------------- strict schema transform


def test_input_schema_is_not_mutated():
    """model_json_schema() results can be cached and shared, so rewriting one in place would corrupt
    every later call — including `structured`'s own second attempt, which rebuilds nothing."""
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


# --------------------------------------------------------------------- the client

from types import SimpleNamespace

from app.services.llm_service import OpenAILLM, streaming_to


class Status(Exception):
    """An error carrying an HTTP status, which is all the provider branches on.

    Deliberately not an SDK exception class: matching on `status_code` keeps openai's exception
    hierarchy out of this module's contract, and lets this test file run without the package.
    """

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def reply(content="", refusal=None, finish_reason="stop", usage=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def delta(content):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))], usage=None)


def usage_chunk(prompt_tokens=10, completion_tokens=3):
    """The real shape of OpenAI's final streamed chunk: counts, and no choices at all."""
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeOpenAI:
    """Mirrors the nested call path the production code uses: client.chat.completions.create()."""

    def __init__(self, replies=None, chunks=None, error=None):
        self.calls: list[dict] = []
        self.retrieved: list[str] = []
        self._replies = list(replies or [])
        self._chunks = list(chunks or [])
        self._error = error
        self.chat = SimpleNamespace(completions=self)
        self.models = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        if kwargs.get("stream"):
            return iter(self._chunks)
        return self._replies.pop(0) if self._replies else reply("")

    def retrieve(self, model):
        self.retrieved.append(model)
        if self._error is not None:
            raise self._error
        return SimpleNamespace(id=model)

    def with_options(self, **kwargs):
        self.options = kwargs
        return self


def build(**kwargs):
    client = FakeOpenAI(**kwargs)
    return OpenAILLM(client=client, api_key="sk-test"), client


def test_available_needs_no_network_call():
    """/health is polled every second by the readiness probe and twice per Streamlit rerun; a
    billable round trip per poll would answer a question a hosted API cannot usefully answer."""
    llm, client = build()
    assert llm.available() is True
    assert client.calls == []
    assert client.retrieved == []


def test_available_is_false_without_a_key():
    llm = OpenAILLM(client=FakeOpenAI(), api_key="")
    assert llm.available() is False


def test_a_fatal_status_demotes_the_client_permanently():
    """401/403/404 will not fix themselves inside a request, so the remaining stages of the same
    question should stop paying for calls that cannot succeed."""
    llm, _ = build(error=Status(401))
    assert llm.available() is True

    assert llm.complete("q") == ""
    assert llm.available() is False
    assert llm.structured("q", RewrittenQuery) is None


def test_a_rate_limit_does_not_demote_the_client():
    """429 is transient. Treating it as fatal would take the provider down for the whole process
    because one question arrived during a burst."""
    llm, _ = build(error=Status(429))
    assert llm.complete("q") == ""
    assert llm.available() is True


def test_failures_never_raise():
    llm, _ = build(error=RuntimeError("connection reset"))
    assert llm.complete("q") == ""
    assert llm.structured("q", RewrittenQuery) is None


def test_warm_verifies_the_model_and_swallows_failures():
    """Services.warm() calls this unguarded, so it must not raise. Its value is turning a wrong key
    or a mistyped model id into one startup warning instead of five failing stages per question."""
    llm, client = build()
    llm.warm()
    assert client.retrieved == [llm.model]
    assert client.options["max_retries"] == 0

    broken, _ = build(error=Status(404))
    broken.warm()
    assert broken.available() is False


def test_the_answer_model_writes_and_the_judge_model_judges():
    """The flagship/cheap split falls on the Protocol's own seam: complete() has one caller,
    structured() has four."""
    llm, client = build(
        replies=[reply("An answer."), reply('{"query": "rewritten"}')]
    )
    llm.complete("write something")
    llm.structured("rewrite this", RewrittenQuery)

    assert client.calls[0]["model"] == llm.model
    assert client.calls[1]["model"] == llm.judge_model
    assert llm.model != llm.judge_model


def test_structured_sends_a_strict_schema():
    llm, client = build(replies=[reply('{"claims": []}')])
    llm.structured("audit", GroundingReport)

    sent = client.calls[0]["response_format"]["json_schema"]
    assert sent["strict"] is True
    assert sent["name"] == "GroundingReport"
    assert sent["schema"]["additionalProperties"] is False
    assert "support" in sent["schema"]["$defs"]["ClaimCheck"]["required"]


def test_a_refusal_is_not_retried():
    """A refusal is a decision, not a parse failure. Sampling again pays twice for the same
    answer."""
    llm, client = build(replies=[reply(refusal="I cannot help with that.")])
    assert llm.structured("q", RewrittenQuery) is None
    assert len(client.calls) == 1


def test_invalid_json_is_retried_once():
    llm, client = build(replies=[reply("not json"), reply("still not json")])
    assert llm.structured("q", RewrittenQuery) is None
    assert len(client.calls) == 2


def test_a_second_attempt_can_succeed():
    llm, client = build(replies=[reply("{oops"), reply('{"query": "second try"}')])
    result = llm.structured("q", RewrittenQuery)
    assert result is not None and result.query == "second try"
    assert len(client.calls) == 2


def test_truncated_output_is_not_retried():
    """Truncated JSON raises the same error as malformed JSON and so looks retryable, but a retry
    hits the same limit."""
    llm, client = build(replies=[reply('{"query": "half', finish_reason="length")])
    assert llm.structured("q", RewrittenQuery) is None
    assert len(client.calls) == 1


def test_streaming_matches_blocking_and_emits_tokens_in_order():
    llm, _ = build(chunks=[delta("The keeper "), delta("served "), delta("thirty-one years.")])
    seen = []
    with streaming_to(lambda kind, text: seen.append((kind, text))):
        streamed = llm.complete("q")

    blocking, _client = build(replies=[reply("The keeper served thirty-one years.")])
    assert streamed == blocking.complete("q") == "The keeper served thirty-one years."
    assert [t for k, t in seen if k == "token"] == ["The keeper ", "served ", "thirty-one years."]
    assert [k for k, _ in seen].count("start") == 1


def test_the_final_usage_chunk_has_no_choices_and_must_not_crash():
    """Regression. With include_usage the last chunk carries the counts and an *empty* choices
    list, so indexing it unconditionally raises IndexError on the final chunk of every streamed
    answer — and never on the blocking path, where it cannot be observed."""
    llm, _ = build(chunks=[delta("hello "), delta("world"), usage_chunk()])
    seen = []
    with streaming_to(lambda kind, text: seen.append((kind, text))):
        assert llm.complete("q") == "hello world"
    assert [t for k, t in seen if k == "token"] == ["hello ", "world"]


def test_streamed_calls_ask_for_usage():
    llm, client = build(chunks=[delta("x"), usage_chunk()])
    with streaming_to(lambda kind, text: None):
        llm.complete("q")
    assert client.calls[0]["stream_options"] == {"include_usage": True}
    assert client.calls[0]["stream"] is True


def test_each_generation_announces_itself():
    """An answer that fails verification is regenerated. Without a marker per generation the reader
    would see the replacement appended to the draft it replaced."""
    llm, _ = build(chunks=[delta("a "), delta("b")])
    seen = []
    with streaming_to(lambda kind, text: seen.append(kind)):
        llm.complete("first")
        llm.complete("second")

    assert seen.count("start") == 2


def test_the_sink_is_removed_when_the_block_ends():
    """Streaming is a property of the request, not of the client, so the next caller outside the
    block must get the blocking path back rather than inheriting the last one's sink."""
    llm, client = build(chunks=[delta("x")], replies=[reply("x")])
    with streaming_to(lambda kind, text: None):
        llm.complete("q")
    llm.complete("q")

    assert client.calls[0].get("stream") is True
    assert client.calls[1].get("stream") is not True


def test_a_stream_that_breaks_midway_keeps_what_arrived():
    def broken():
        yield delta("partial ")
        raise RuntimeError("connection reset")

    llm, client = build()
    client._chunks = broken()
    with streaming_to(lambda kind, text: None):
        assert llm.complete("q") == "partial"


def test_temperature_can_be_omitted_for_models_that_reject_it():
    from app.settings import Settings

    import app.services.llm_service as module

    original = module.get_settings
    module.get_settings = lambda: Settings(_env_file=None, openai_send_temperature=False)
    try:
        llm, client = build(replies=[reply("ok")])
        llm.complete("q")
        assert "temperature" not in client.calls[0]
    finally:
        module.get_settings = original


class RejectsTemperature(FakeOpenAI):
    """Reproduces gpt-5-mini: a 400 for any call carrying an explicit temperature.

    Written as a behaving fake rather than a one-shot error so the production retry is exercised
    for real — a client that raised once and then accepted anything would pass even if the retry
    still sent the temperature.
    """

    def create(self, **kwargs):
        if "temperature" in kwargs:
            self.calls.append(kwargs)
            raise Status400("Unsupported value: 'temperature' does not support 0.0 with this model")
        return super().create(**kwargs)


class Status400(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.status_code = 400


def test_a_model_rejecting_temperature_is_retried_without_it():
    """The 400 arrives before any generation, so the retry is free — and without it every answer
    from such a model would come back empty. Found live: gpt-5-mini only accepts its default."""
    client = RejectsTemperature(replies=[reply("ok")])
    llm = OpenAILLM(client=client, api_key="sk-test")

    assert llm.complete("q") == "ok"
    assert "temperature" in client.calls[0], "the first attempt still tries it"
    assert "temperature" not in client.calls[1]


def test_the_rejection_is_learned_once_not_paid_for_every_call():
    client = RejectsTemperature(replies=[reply("one"), reply("two")])
    llm = OpenAILLM(client=client, api_key="sk-test")

    llm.complete("q")
    llm.complete("q")
    assert len(client.calls) == 3, "one rejected attempt, then two clean calls"


def test_only_the_refusing_model_loses_its_temperature():
    """The judging stages are pinned to 0 for determinism, which the evaluation sweep depends on.
    A global flag would have unpinned them just because the answer model objected."""

    class OnlyAnswerModelRefuses(FakeOpenAI):
        def create(self, **kwargs):
            if "temperature" in kwargs and kwargs["model"] == "picky":
                self.calls.append(kwargs)
                raise Status400("temperature is not supported with this model")
            return super().create(**kwargs)

    client = OnlyAnswerModelRefuses(replies=[reply("ok"), reply('{"query": "x"}')])
    llm = OpenAILLM(model="picky", judge_model="agreeable", client=client, api_key="sk-test")

    llm.complete("q")
    llm.structured("q", RewrittenQuery)
    assert "temperature" not in client.calls[1], "answer model learned the rejection"
    assert client.calls[2]["temperature"] == 0.0, "judge model keeps it"


def test_an_unrelated_400_is_not_retried():
    """Otherwise every bad request would be sent twice, and the second failure would be reported."""
    client = FakeOpenAI(error=Status400("messages: too many tokens"))
    llm = OpenAILLM(client=client, api_key="sk-test")

    assert llm.complete("q") == ""
    assert len(client.calls) == 1


def test_a_streamed_answer_also_survives_a_temperature_rejection():
    """The streaming path builds its request separately, so it needs its own guarantee."""
    client = RejectsTemperature(chunks=[delta("hello "), delta("there"), usage_chunk()])
    llm = OpenAILLM(client=client, api_key="sk-test")

    seen: list[tuple[str, str]] = []
    with streaming_to(lambda kind, text: seen.append((kind, text))):
        assert llm.complete("q") == "hello there"
    assert [kind for kind, _ in seen] == ["start", "token", "token"]


def test_blocking_calls_send_only_what_is_expected():
    """Instrumentation must not change the wire payload, so the assertion is on the exact kwarg set
    rather than on the ones we care about — an extra key added by tracing has to fail here."""
    llm, client = build(replies=[reply("ok")])
    llm.complete("q", system="sys")
    assert set(client.calls[0]) == {"model", "messages", "temperature"}
    assert client.calls[0]["messages"][0]["role"] == "system"


# --------------------------------------------------------------------- provider selection


def dispatch(monkeypatch, **overrides):
    """Resolves get_llm() against explicit settings, never the developer's .env.

    `_env_file=None` is the pattern test_tracing.py established for exactly this: otherwise whoever
    runs the suite decides the result, and a real key would make these assertions pass or fail based
    on the machine rather than the code.
    """
    from app.settings import Settings
    import app.services.llm_service as module

    monkeypatch.setattr(module, "get_settings", lambda: Settings(_env_file=None, **overrides))
    return type(module.get_llm()).__name__


def test_openai_is_selected_when_a_key_is_present(monkeypatch):
    assert dispatch(monkeypatch, llm_provider="openai", openai_api_key="sk-x") == "OpenAILLM"


def test_openai_without_a_key_degrades_rather_than_raising(monkeypatch):
    """A missing key is a configuration mistake, not a reason to fail every request. Nodes already
    treat NullLLM as "no model" and return passages."""
    assert dispatch(monkeypatch, llm_provider="openai", openai_api_key="") == "NullLLM"


def test_none_is_an_explicit_choice(monkeypatch):
    """What CI and this suite use. Says "no model" without having to unset a key that may be needed
    by something else on the same machine."""
    assert dispatch(monkeypatch, llm_provider="none", openai_api_key="sk-x") == "NullLLM"


def test_a_key_alone_does_not_switch_provider(monkeypatch):
    """The decision about what leaves the machine is made in config, not inferred from a secret
    that may have been set for another project entirely — the same stance enable_tracing takes.

    Identical in body to the test above by construction: with only "openai" and "none" left, "a
    provider that is not openai" *is* "none". Kept separate because the two assertions stop being
    the same the moment a third provider exists, and that is when the stance needs pinning.
    """
    assert dispatch(monkeypatch, llm_provider="none", openai_api_key="sk-x") == "NullLLM"


def test_a_provider_with_no_branch_degrades_instead_of_billing_openai(monkeypatch):
    """The terminal `return NullLLM()` in get_llm, which the Literal makes unreachable today.

    Cannot go through `dispatch`: Settings would reject the value before get_llm ever sees it, which
    is the point of the Literal but also why this branch needs a fake to reach. What it guards is
    widening the Literal without adding a branch — a fallthrough would hand back OpenAILLM and bill
    a key the operator set for openai against questions they routed elsewhere.
    """
    from app.settings import Settings
    import app.services.llm_service as module

    # Proxies a real Settings for every other field so that a regression here fails on the
    # assertion — "OpenAILLM" != "NullLLM" — rather than on OpenAILLM's constructor tripping over a
    # half-built stub, which would look like a broken test instead of a billed one.
    configured = Settings(_env_file=None, llm_provider="openai", openai_api_key="sk-would-be-billed")

    class WidenedSettings:
        llm_provider = "anthropic"

        def __getattr__(self, name):
            return getattr(configured, name)

    monkeypatch.setattr(module, "get_settings", lambda: WidenedSettings())
    assert type(module.get_llm()).__name__ == "NullLLM"


@pytest.mark.parametrize("provider", ["gpt", "ollama"])
def test_an_unknown_provider_is_rejected_at_construction(provider):
    """Loudly, at startup, rather than by quietly becoming NullLLM and returning passages forever.

    "ollama" is on the list deliberately. It was a provider until its client was deleted, so a .env
    left over from then must stop the process rather than answer every question with excerpts — and
    putting the literal back in the Literal without a client to serve it must fail here.
    """
    from pydantic import ValidationError

    from app.settings import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider=provider)
