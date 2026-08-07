from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Protocol, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.services import tracing

logger = logging.getLogger(__name__)

Schema = TypeVar("Schema", bound=BaseModel)

# Where generated tokens go while a request wants to watch them arrive.
#
# Context-local rather than a parameter so that streaming is a property of the caller instead of
# something every node between the endpoint and the model has to know about and forward. The graph,
# its nodes and the LLM protocol are all unchanged; only the endpoint that wants tokens opts in.
#
# Contexts are per-thread, so the sink must be installed in the same thread that runs the graph.
_token_sink: ContextVar[Callable[[str, str], None] | None] = ContextVar("token_sink", default=None)


def parse_keep_alive(value: str) -> int | str:
    """Ollama takes either a number of seconds or a duration string like "10m".

    A bare number has to be sent as a number: the string "-1" is neither, and Ollama rejects the
    whole request with `time: missing unit in duration "-1"` — which fails every completion, not
    just the residency hint attached to it.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


@contextmanager
def streaming_to(sink: Callable[[str, str], None]) -> Iterator[None]:
    """Forwards generated tokens to `sink` for the duration of the block.

    The sink is called with ("start", "") when a completion begins and ("token", text) for each
    chunk. The start marker matters because an answer that fails self-check is regenerated, and a
    reader watching the first attempt needs to see it replaced rather than appended to.
    """
    token = _token_sink.set(sink)
    try:
        yield
    finally:
        _token_sink.reset(token)


class LLM(Protocol):
    """The surface every LLM node depends on.

    A Protocol rather than a concrete class so tests can substitute a scripted stand-in
    without a running model, and so a node never needs to know which backend it is talking
    to.
    """

    def available(self) -> bool: ...

    def complete(self, prompt: str, system: str = "") -> str: ...

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None: ...


class OllamaLLM:
    """Ollama client with schema-constrained decoding and a hard rule: never raise.

    A local 8B model produces malformed or out-of-range output often enough that treating it
    as an exception would take down the whole query. Failures return None so the calling node
    can fall back to a deterministic default instead.
    """

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        num_ctx: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.llm_model
        self.host = host or settings.llm_host
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.num_ctx = num_ctx or settings.llm_context_tokens
        self.keep_alive = parse_keep_alive(settings.llm_keep_alive)
        self._client = ollama.Client(
            host=self.host, timeout=timeout or settings.llm_timeout_seconds
        )
        self._is_available = False
        self._checked_until = 0.0

    def available(self, refresh: bool = False) -> bool:
        """Whether the model is loadable, cached for a few seconds.

        `/health` is polled by the readiness probe once a second, by the Docker healthcheck every
        thirty, and twice by every Streamlit rerun. Each uncached answer is an HTTP round trip,
        and when Ollama is unreachable-but-not-refused it blocks for the full client timeout and
        logs a warning — so an outage produced hundreds of slow, identical log lines.
        """
        now = time.monotonic()
        if not refresh and now < self._checked_until:
            return self._is_available

        try:
            names = {m.model for m in self._client.list().models}
            result = any(n == self.model or n.startswith(f"{self.model}:") for n in names)
        except Exception as error:
            if self._is_available or not self._checked_until:
                logger.warning("ollama unreachable at %s: %s", self.host, error)
            result = False

        self._is_available = result
        self._checked_until = now + get_settings().llm_availability_ttl_seconds
        return result

    def warm(self) -> None:
        """Loads the model now so the first real question does not pay for it.

        Ollama unloads after five minutes idle, and reloading an 8B model measured ~10s. That
        cost otherwise lands on whichever question happens to be first — including the first one
        after every restart, which is the one that forms the impression.
        """
        try:
            self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": "ok"}],
                options={**self._options(), "num_predict": 1},
                keep_alive=self.keep_alive,
            )
        except Exception as error:
            logger.warning("ollama warm-up failed: %s", error)

    def complete(self, prompt: str, system: str = "") -> str:
        sink = _token_sink.get()
        if sink is not None:
            return self._complete_streaming(prompt, system, sink)
        messages = self._messages(prompt, system)
        with tracing.llm_span("generate", self.model, messages, **self._options()) as call:
            try:
                response = self._client.chat(
                    model=self.model,
                    messages=messages,
                    options=self._options(),
                    keep_alive=self.keep_alive,
                )
            except Exception as error:
                logger.warning("ollama completion failed: %s", error)
                return ""
            # The response is kept rather than reduced to its text immediately: the token counts
            # and the prefill/decode split live on it, and they are the whole point of tracing a
            # model call.
            text = (response.message.content or "").strip()
            call.record(text, response)
            return text

    def _complete_streaming(self, prompt: str, system: str, sink) -> str:
        """Same completion, forwarded token by token as it arrives.

        Returns the whole answer exactly as the blocking path does, so every node downstream —
        including the self-check that may reject it — is unaffected by whether anyone was watching.
        """
        parts: list[str] = []
        messages = self._messages(prompt, system)
        with tracing.llm_span(
            "generate", self.model, messages, streamed=True, **self._options()
        ) as call:
            final = None
            try:
                sink("start", "")
                for chunk in self._client.chat(
                    model=self.model,
                    messages=messages,
                    options=self._options(),
                    keep_alive=self.keep_alive,
                    stream=True,
                ):
                    piece = chunk.message.content or ""
                    if piece:
                        parts.append(piece)
                        sink("token", piece)
                    # Counts arrive only on the closing chunk, so the last one seen is the one
                    # carrying them.
                    final = chunk
            except Exception as error:
                logger.warning("ollama streaming completion failed: %s", error)
            text = "".join(parts).strip()
            call.record(text, final)
            return text

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None:
        """Constrains decoding to the schema, then validates and retries once.

        Schema-constrained decoding makes malformed JSON rare but not impossible, and it
        cannot enforce semantics — a score outside 0..1 still parses. Validation is therefore
        the real gate; the retry exists because a second sample often succeeds where the
        first drifted.
        """
        messages = self._messages(prompt, system)
        for attempt in (1, 2):
            # One span per attempt, so a retry is visible as a retry rather than as a single slow
            # call — the second sample is a real cost and hiding it inside the first would make
            # the schema look cheaper than it is.
            with tracing.llm_span(
                schema.__name__,
                self.model,
                messages,
                schema=schema.__name__,
                attempt=attempt,
                **self._options(),
            ) as call:
                try:
                    response = self._client.chat(
                        model=self.model,
                        messages=messages,
                        format=schema.model_json_schema(),
                        options=self._options(),
                        keep_alive=self.keep_alive,
                    )
                    content = response.message.content or ""
                    call.record(content, response)
                    return schema.model_validate_json(content)
                except (ValidationError, json.JSONDecodeError) as error:
                    logger.warning(
                        "structured output invalid (attempt %d/2) for %s: %s",
                        attempt,
                        schema.__name__,
                        error,
                    )
                except Exception as error:
                    logger.warning("ollama structured call failed: %s", error)
                    return None
        return None

    def _messages(self, prompt: str, system: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": system}] if system else []
        return messages + [{"role": "user", "content": prompt}]

    def _options(self) -> dict:
        return {"temperature": self.temperature, "num_ctx": self.num_ctx}


class NullLLM:
    """Stands in when no model is reachable, so the graph degrades instead of failing.

    Keeps the pipeline usable when Ollama is down and lets the test suite run without a
    4.7 GB download.
    """

    def available(self) -> bool:
        return False

    def complete(self, prompt: str, system: str = "") -> str:
        return ""

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None:
        return None


def get_llm() -> LLM:
    llm = OllamaLLM()
    return llm if llm.available() else NullLLM()
