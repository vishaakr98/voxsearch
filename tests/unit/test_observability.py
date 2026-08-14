"""Tracing must be invisible until it is asked for.

The `langsmith` SDK is importable in this project whether or not anyone wants it — it arrives
under `langgraph` — and it switches itself on from the environment. These tests pin the two
properties that follow: nothing is sent unless the flag says so, and nothing about a model call
changes because someone is watching it.
"""

from types import SimpleNamespace

import pytest

from app.settings import Settings
from app import observability


TRACING_ENV = (
    "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2",
    "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_PROJECT",
    "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS",
)


@pytest.fixture(autouse=True)
def clean_env():
    """Isolates each test from tracing state, in both directions.

    Cleaning up afterwards matters as much as beforehand, and monkeypatch cannot do it:
    `configure()` writes to `os.environ` itself, so nothing undoes those writes at teardown. One
    test enabling tracing therefore left it enabled for every test after it — and with a real key
    in `.env`, that made the suite upload its own traces to LangSmith. It was observed doing so.
    """
    import os

    saved = {name: os.environ.pop(name, None) for name in TRACING_ENV}
    try:
        yield
    finally:
        for name in TRACING_ENV:
            os.environ.pop(name, None)
            if saved[name] is not None:
                os.environ[name] = saved[name]


def defaults(**overrides) -> Settings:
    """Settings as the code defines them, ignoring any .env on this machine.

    Without `_env_file=None` these tests read the developer's own configuration: a real key and
    `VOXSEARCH_ENABLE_TRACING=true` in .env — exactly what someone using this feature will have —
    turned "tracing is off by default" into a failure about their machine rather than the code.
    """
    return Settings(_env_file=None, **overrides)


def test_tracing_is_off_by_default():
    assert defaults().enable_tracing is False
    assert observability.configure(defaults()) is False
    assert observability.is_enabled() is False


def test_a_stray_environment_variable_cannot_turn_tracing_on(monkeypatch):
    """The SDK activates on LANGSMITH_TRACING. Since it is importable here by accident, that
    variable set for some other project — plus a key — would otherwise start uploading prompts
    without a line of this codebase changing."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")

    assert observability.configure(defaults(enable_tracing=False)) is False
    assert observability.is_enabled() is False
    assert "LANGSMITH_TRACING" not in __import__("os").environ


def test_enabling_without_a_key_does_not_pretend_to_trace(monkeypatch):
    """Better to say so than to run as if traces were being recorded when none are."""
    assert observability.configure(defaults(enable_tracing=True)) is False
    assert observability.is_enabled() is False


def test_the_key_can_come_from_settings_rather_than_the_environment():
    """`.env` is where the other settings live, so it is where a reader will put this one. But
    pydantic-settings parses that file for this class without ever putting what it finds into the
    environment — which is the only place the SDK looks — so a key written there reached nobody."""
    import os

    settings = defaults(enable_tracing=True, langsmith_api_key="ls__from_settings")
    assert observability.configure(settings) is True
    assert os.environ["LANGSMITH_API_KEY"] == "ls__from_settings"


def test_an_environment_key_still_works_without_one_in_settings(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__from_env")
    assert observability.configure(defaults(enable_tracing=True)) is True


def test_enabling_with_a_key_sets_the_sdk_switches(monkeypatch):
    import os

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")
    assert observability.configure(defaults(enable_tracing=True, tracing_project="proj")) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "proj"


def test_hide_io_masks_payloads(monkeypatch):
    import os

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")
    observability.configure(defaults(enable_tracing=True, tracing_hide_io=True))
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_spans_are_inert_when_tracing_is_off():
    with observability.span("anything", detail=1):
        pass
    span = observability.llm_span(
        "generate", "gpt-4o", [{"role": "user", "content": "hi"}], provider="openai"
    )
    with span as call:
        call.record("some answer", None)
    assert observability.current_run_tree() is None


def response(prompt_tokens=1200, completion_tokens=80, cached=None):
    """A ChatCompletion as far as the token extraction is concerned.

    Nested under `usage`, which is the part that matters: the counts are not attributes of the
    response itself, so reading the top level finds nothing.
    """
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    if cached is not None:
        usage.prompt_tokens_details = SimpleNamespace(cached_tokens=cached)
    return SimpleNamespace(usage=usage)


def test_token_counts_are_read_from_the_response():
    """`complete` returns the string, so without this the counts would be discarded with the rest of
    the response and every trace would show a call that apparently cost nothing."""
    assert observability._usage(response()) == {
        "input_tokens": 1200,
        "output_tokens": 80,
        "total_tokens": 1280,
    }


def test_a_response_without_counts_reports_none():
    """Not zeros. A streamed call whose usage chunk never arrived reported no counts; saying 0 would
    make it indistinguishable from a call that really was free."""
    assert observability._usage(object()) == {}


def test_cached_prompt_tokens_are_surfaced():
    """The same system prompt is resent on all five stages, so prompt caching is the main lever on
    cost — and a lever nobody adjusts if it is invisible."""
    assert observability._cached_tokens(response(cached=1024)) == {"cached_prompt_tokens": 1024}
    assert observability._cached_tokens(response()) == {}


def test_a_recorded_call_carries_the_counts_and_the_cache_metadata():
    """Everything in `record` runs inside one try/except that logs and moves on, so a mistake there
    is invisible except as metadata that quietly stopped arriving."""
    run = SimpleNamespace(outputs=None, extra={})
    observability.LLMCall(run).record("an answer", response(cached=512))

    assert run.outputs["usage_metadata"]["total_tokens"] == 1280
    assert run.extra["metadata"]["cached_prompt_tokens"] == 512


def test_recording_without_a_span_is_harmless():
    observability.LLMCall().record("text", response())
