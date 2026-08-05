from __future__ import annotations

import json
import logging
import time
from typing import Protocol, TypeVar

import ollama
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

Schema = TypeVar("Schema", bound=BaseModel)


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
        self.keep_alive = settings.llm_keep_alive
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
        try:
            response = self._client.chat(
                model=self.model,
                messages=self._messages(prompt, system),
                options=self._options(),
                keep_alive=self.keep_alive,
            )
        except Exception as error:
            logger.warning("ollama completion failed: %s", error)
            return ""
        return (response.message.content or "").strip()

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None:
        """Constrains decoding to the schema, then validates and retries once.

        Schema-constrained decoding makes malformed JSON rare but not impossible, and it
        cannot enforce semantics — a score outside 0..1 still parses. Validation is therefore
        the real gate; the retry exists because a second sample often succeeds where the
        first drifted.
        """
        for attempt in (1, 2):
            try:
                response = self._client.chat(
                    model=self.model,
                    messages=self._messages(prompt, system),
                    format=schema.model_json_schema(),
                    options=self._options(),
                    keep_alive=self.keep_alive,
                )
                return schema.model_validate_json(response.message.content or "")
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
