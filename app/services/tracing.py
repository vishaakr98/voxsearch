"""LangSmith tracing, off unless asked for.

Two things this module exists to guarantee.

**Nothing leaves the machine unless `enable_tracing` says so.** The `langsmith` SDK is importable
here whether or not anyone asked for it — it arrives as a transitive dependency of `langgraph` —
and it activates on `LANGSMITH_TRACING` in the environment. That means a variable set for some
other project, plus an API key, would be enough to start uploading prompts. So the environment is
configured from settings rather than read from, and tracing is explicitly disabled when the flag
is off rather than merely left alone.

**Tracing never breaks a query.** The same rule the LLM layer holds itself to. An unreachable
endpoint, a missing key, a rejected payload: one warning, and the answer still goes out. This
follows `evaluation/tracking.py`, which has taken the same position on MLflow since it was written.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Set from settings so a stray value in the environment cannot turn tracing on by itself.
_TRACING_VARS = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING_V2")


def configure(settings: Settings | None = None) -> bool:
    """Applies the tracing decision to the environment. Returns whether tracing is on.

    Called once at startup. When the flag is off this actively clears the SDK's switches, because
    leaving them alone is not the same as leaving them unset.
    """
    settings = settings or get_settings()

    if not settings.enable_tracing:
        for name in _TRACING_VARS:
            os.environ.pop(name, None)
        # Said out loud rather than returned quietly. Tracing that is off looks exactly like
        # tracing that is broken — same empty project, same silent log — and the only way to tell
        # them apart from the outside is for the decision to appear in the startup log either way.
        logger.info("tracing disabled: set VOXSEARCH_ENABLE_TRACING=true to send traces")
        return False

    # Accepted from settings as well as the environment, so the key can live in .env beside
    # everything else. The SDK only reads the environment, so a key found in settings is published
    # there rather than left where nothing will look for it.
    key = settings.langsmith_api_key or os.environ.get("LANGSMITH_API_KEY") or os.environ.get(
        "LANGCHAIN_API_KEY"
    )
    if not key:
        logger.warning(
            "enable_tracing is on but no LANGSMITH_API_KEY is set — in the environment or in "
            ".env — so nothing will be traced"
        )
        for name in _TRACING_VARS:
            os.environ.pop(name, None)
        return False

    os.environ["LANGSMITH_API_KEY"] = key
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ.setdefault("LANGSMITH_PROJECT", settings.tracing_project)
    if settings.tracing_hide_io:
        os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
        os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"

    logger.warning(
        "tracing enabled: prompts%s are being sent to LangSmith project %r",
        " and answers" if not settings.tracing_hide_io else " (hidden)",
        os.environ["LANGSMITH_PROJECT"],
    )
    return True


def is_enabled() -> bool:
    """Whether tracing is currently active, decided by the SDK rather than guessed."""
    try:
        from langsmith.utils import tracing_is_enabled
    except ImportError:
        return False
    try:
        return bool(tracing_is_enabled())
    except Exception:  # noqa: BLE001 - never let a tracing question fail a request
        return False


def flush() -> None:
    """Waits for queued traces to be sent.

    The SDK batches uploads on a background thread, and under a server that exits without warning
    those batches are simply lost (langsmith-sdk#457). Called on shutdown so a short-lived run
    still produces the traces it recorded.

    The queue belongs to the client the spans posted through, which is the process-wide singleton
    the SDK hands out lazily — not to `Client()`, which builds a fresh one with an empty queue and
    would drain nothing while appearing to work.
    """
    if not is_enabled():
        return
    try:
        from langsmith.run_trees import get_cached_client

        get_cached_client().flush()
    except Exception as error:  # noqa: BLE001
        logger.warning("could not flush traces: %s", error)


@contextmanager
def span(name: str, run_type: str = "chain", **metadata: Any) -> Iterator[None]:
    """A traced block, or a plain one when tracing is off.

    Used for the stages that are not model calls — ingestion, mainly — where the work is worth
    seeing in a trace but there is no prompt to record.
    """
    if not is_enabled():
        yield
        return
    try:
        from langsmith import trace as ls_trace
    except ImportError:
        yield
        return

    try:
        with ls_trace(name=name, run_type=run_type, metadata=metadata or None):
            yield
    except Exception as error:  # noqa: BLE001 - a failed span must not fail the work inside it
        logger.warning("tracing span %r failed: %s", name, error)
        yield


class LLMCall:
    """Collects what a model call produced, for whichever span is watching.

    Always handed to the caller, tracing or not, so the call site reads the same either way and
    has no branch to get wrong.
    """

    def __init__(self, run: Any = None) -> None:
        self._run = run

    def record(self, text: str, response: Any = None) -> None:
        """Attaches the completion and whatever counts the provider reported.

        Ollama returns `prompt_eval_count` and `eval_count` on the response, plus separate
        `prompt_eval_duration` and `eval_duration` — so a trace can show prefill against decode,
        which is the split that decides where a slow answer actually went. OpenAI reports counts
        under `usage` and no durations, so the timing metadata is simply absent there.
        """
        if self._run is None:
            return
        outputs: dict[str, Any] = {
            "messages": [
                {"role": "assistant", "content": [{"type": "text", "text": text}]}
            ]
        }
        counts = _usage(response)
        if counts:
            outputs["usage_metadata"] = counts
        try:
            self._run.outputs = outputs
            timings = _timings(response)
            if timings:
                self._run.extra.setdefault("metadata", {}).update(timings)
            cached = _cached_tokens(response)
            if cached:
                self._run.extra.setdefault("metadata", {}).update(cached)
        except Exception as error:  # noqa: BLE001
            logger.warning("could not record LLM span output: %s", error)


def _usage(response: Any) -> dict[str, int]:
    """Token counts, from whichever provider shape the response happens to be.

    Ollama puts them on the response itself; OpenAI nests them under `usage` with different names.
    Both are normalised to the same three keys so LangSmith renders and costs them identically.
    """
    prompt = getattr(response, "prompt_eval_count", None)
    completion = getattr(response, "eval_count", None)

    if prompt is None and completion is None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            # input_tokens/output_tokens are accepted too, so this survives a move to the
            # Responses API without another branch.
            prompt = getattr(usage, "prompt_tokens", None)
            if prompt is None:
                prompt = getattr(usage, "input_tokens", None)
            completion = getattr(usage, "completion_tokens", None)
            if completion is None:
                completion = getattr(usage, "output_tokens", None)

    if prompt is None and completion is None:
        return {}
    prompt, completion = int(prompt or 0), int(completion or 0)
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
    }


def _cached_tokens(response: Any) -> dict[str, int]:
    """How much of the prompt the provider served from its cache.

    Worth surfacing because the same system prompt is resent on every one of the five stages, so
    prompt caching is the main lever on cost — and a lever nobody adjusts if it is invisible.
    """
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
    cached = getattr(details, "cached_tokens", None) if details is not None else None
    return {"cached_prompt_tokens": int(cached)} if cached else {}


def _timings(response: Any) -> dict[str, float]:
    """Ollama reports durations in nanoseconds; traces are easier to read in seconds.

    Ollama only — OpenAI reports no durations, so every getattr misses and this returns {}. The
    absence is by design, not a gap.
    """
    fields = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
    out = {}
    for field in fields:
        value = getattr(response, field, None)
        if value:
            out[f"{field}_s"] = round(int(value) / 1e9, 3)
    return out


@contextmanager
def llm_span(
    name: str,
    model: str,
    messages: list[dict],
    *,
    provider: str = "ollama",
    **metadata: Any,
) -> Iterator[LLMCall]:
    """A span for one model call, in the shape LangSmith renders as a chat run.

    `run_type="llm"` is what turns this into a conversation view with token counts rather than an
    opaque box, and it requires the message shape below plus `ls_provider` / `ls_model_name`.

    `provider` is an explicit parameter rather than something a caller sneaks in through
    **metadata. That would work — metadata is merged last — but "pass ls_provider to defeat the
    default" is a trick the next reader has to reverse-engineer, and this metadata is a contract
    with LangSmith rather than free-form annotation. Defaults to ollama so existing call sites
    stay as they are.
    """
    if not is_enabled():
        yield LLMCall()
        return
    try:
        from langsmith import trace as ls_trace
    except ImportError:
        yield LLMCall()
        return

    try:
        with ls_trace(
            name=name,
            run_type="llm",
            inputs={"messages": messages},
            metadata={"ls_provider": provider, "ls_model_name": model, **metadata},
        ) as run:
            yield LLMCall(run)
    except Exception as error:  # noqa: BLE001 - a failed span must not fail the call it wraps
        logger.warning("tracing LLM span %r failed: %s", name, error)
        yield LLMCall()


def current_run_tree():
    """The run this thread is inside, for handing to another thread. None when not tracing.

    The streaming endpoint runs the graph on a thread it spawns, and tracing context is
    context-local exactly like the token sink beside it. Without carrying the parent across, a
    streamed question produces an orphaned trace while a blocking one looks perfectly fine.
    """
    if not is_enabled():
        return None
    try:
        from langsmith.run_helpers import get_current_run_tree

        return get_current_run_tree()
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def continued_from(parent: Any) -> Iterator[None]:
    """Re-attaches to `parent` inside another thread, so its spans join the same trace."""
    if parent is None or not is_enabled():
        yield
        return
    try:
        from langsmith.run_helpers import tracing_context

        with tracing_context(parent=parent):
            yield
    except Exception as error:  # noqa: BLE001
        logger.warning("could not continue trace in worker thread: %s", error)
        yield
