"""Tracing must be invisible until it is asked for.

The `langsmith` SDK is importable in this project whether or not anyone wants it — it arrives
under `langgraph` — and it switches itself on from the environment. These tests pin the property that
follows: nothing is sent unless the flag says so.
"""

import pytest

from app.config import Settings
from app.services import tracing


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
    """The ingestion spans still exist; the model-call spans do not.

    `llm_span` and its `LLMCall`/usage/timing helpers were deleted with the hand-rolled client:
    langchain-core traces every `BaseChatModel` call as `run_type="llm"` with `usage_metadata`
    populated, so ~105 lines existed only because the old client was not a Runnable.
    """
    with tracing.span("anything", detail=1):
        pass
    assert not hasattr(tracing, "llm_span"), "llm_span belongs to langchain-core now"
    assert not hasattr(tracing, "LLMCall")
