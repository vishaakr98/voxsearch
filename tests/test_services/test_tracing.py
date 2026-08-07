"""Tracing must be invisible until it is asked for.

The `langsmith` SDK is importable in this project whether or not anyone wants it — it arrives
under `langgraph` — and it switches itself on from the environment. These tests pin the two
properties that follow: nothing is sent unless the flag says so, and nothing about a model call
changes because someone is watching it.
"""

import pytest

from app.config import Settings
from app.services import tracing
from app.services.llm_service import OllamaLLM, streaming_to
from tests.test_services.test_llm_service import build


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
    assert tracing.configure(defaults()) is False
    assert tracing.is_enabled() is False


def test_a_stray_environment_variable_cannot_turn_tracing_on(monkeypatch):
    """The SDK activates on LANGSMITH_TRACING. Since it is importable here by accident, that
    variable set for some other project — plus a key — would otherwise start uploading prompts
    without a line of this codebase changing."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")

    assert tracing.configure(defaults(enable_tracing=False)) is False
    assert tracing.is_enabled() is False
    assert "LANGSMITH_TRACING" not in __import__("os").environ


def test_enabling_without_a_key_does_not_pretend_to_trace(monkeypatch):
    """Better to say so than to run as if traces were being recorded when none are."""
    assert tracing.configure(defaults(enable_tracing=True)) is False
    assert tracing.is_enabled() is False


def test_the_key_can_come_from_settings_rather_than_the_environment():
    """`.env` is where the other settings live, so it is where a reader will put this one. But
    pydantic-settings parses that file for this class without ever putting what it finds into the
    environment — which is the only place the SDK looks — so a key written there reached nobody."""
    import os

    settings = defaults(enable_tracing=True, langsmith_api_key="ls__from_settings")
    assert tracing.configure(settings) is True
    assert os.environ["LANGSMITH_API_KEY"] == "ls__from_settings"


def test_an_environment_key_still_works_without_one_in_settings(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__from_env")
    assert tracing.configure(defaults(enable_tracing=True)) is True


def test_enabling_with_a_key_sets_the_sdk_switches(monkeypatch):
    import os

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")
    assert tracing.configure(defaults(enable_tracing=True, tracing_project="proj")) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "proj"


def test_hide_io_masks_payloads(monkeypatch):
    import os

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls__pretend")
    tracing.configure(defaults(enable_tracing=True, tracing_hide_io=True))
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_spans_are_inert_when_tracing_is_off():
    with tracing.span("anything", detail=1):
        pass
    with tracing.llm_span("generate", "llama3", [{"role": "user", "content": "hi"}]) as call:
        call.record("some answer", None)
    assert tracing.current_run_tree() is None


def test_instrumentation_does_not_change_what_ollama_is_sent():
    """test_llm_service asserts on the exact kwargs; tracing must stay out of them."""
    llm, client = build(["one ", "two"])
    llm.complete("q")
    assert set(client.calls[0]) == {"model", "messages", "options", "keep_alive"}


def test_instrumentation_does_not_change_the_answer():
    llm, _ = build(["The keeper ", "served."])
    blocking = llm.complete("q")

    llm, _ = build(["The keeper ", "served."])
    with streaming_to(lambda kind, text: None):
        streamed = llm.complete("q")

    assert streamed == blocking == "The keeper served."


class Response:
    """An Ollama ChatResponse as far as the token extraction is concerned."""

    prompt_eval_count = 1200
    eval_count = 80
    total_duration = 5_000_000_000
    load_duration = 1_000_000_000
    prompt_eval_duration = 3_000_000_000
    eval_duration = 1_000_000_000


def test_token_counts_are_read_from_the_ollama_response():
    """Ollama reports these and `complete` used to discard the whole response to keep the string."""
    assert tracing._usage(Response()) == {
        "input_tokens": 1200,
        "output_tokens": 80,
        "total_tokens": 1280,
    }


def test_a_response_without_counts_reports_none():
    assert tracing._usage(object()) == {}


def test_durations_separate_prefill_from_decode():
    """The split that says where a slow answer went: 3s reading the prompt, 1s writing the answer."""
    timings = tracing._timings(Response())
    assert timings["prompt_eval_duration_s"] == 3.0
    assert timings["eval_duration_s"] == 1.0
    assert timings["load_duration_s"] == 1.0


def test_recording_without_a_span_is_harmless():
    tracing.LLMCall().record("text", Response())
