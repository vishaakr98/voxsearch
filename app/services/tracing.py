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

