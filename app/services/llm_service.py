from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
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


# Keywords OpenAI's strict schema mode rejects outright. Stripped rather than translated: they are
# validation hints for Pydantic's benefit, and the model is constrained by the grammar anyway.
_UNSUPPORTED_SCHEMA_KEYS = (
    "default",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
)


def strict_json_schema(schema: dict) -> dict:
    """Rewrites a Pydantic JSON schema into the subset OpenAI's strict mode accepts.

    Strict mode requires `additionalProperties: false` and every property listed in `required` —
    but two of this project's schemas have defaulted fields (`ChunkVerdict.quote`,
    `ClaimCheck.support`) which Pydantic therefore leaves out of `required`, so the schema as
    generated is rejected.

    Promoting those to required **on the wire** is safe precisely because the Pydantic model still
    declares the default: the model must now emit `"quote": ""` rather than omitting the key, and
    `model_validate_json` accepts that identically. Which is why this lives here and not in the
    nodes — four node modules and their schemas stay exactly as they are.

    Property order is preserved by mutating a copy in place rather than rebuilding: dict order is
    load-bearing for `QueryClassification`, whose `reason` field is declared first so that
    constrained decoding produces the reasoning before the labels.

    Does not mutate the input — `model_json_schema()` results may be cached and shared.
    """
    return _strictify(deepcopy(schema))


def _strictify(node: object) -> object:
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node

    for key in _UNSUPPORTED_SCHEMA_KEYS:
        node.pop(key, None)

    for key in ("properties", "$defs", "definitions"):
        section = node.get(key)
        if isinstance(section, dict):
            for name, child in section.items():
                section[name] = _strictify(child)

    for key in ("items", "prefixItems", "additionalItems"):
        if key in node:
            node[key] = _strictify(node[key])

    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(node.get(key), list):
            node[key] = [_strictify(item) for item in node[key]]

    properties = node.get("properties")
    if isinstance(properties, dict):
        node["additionalProperties"] = False
        # Every property, in declaration order. Strict mode has no notion of an optional field.
        node["required"] = list(properties)

    return node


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


def structured_or_none(
    llm: LLM, schema: type[Schema], prompt: str, system: str = ""
) -> Schema | None:
    """The one place that owns "ask for structured output, or get None".

    Every LLM node fails open on None rather than raising — `query_analysis.py:159`,
    `relevance_score.py:144`, `requery.py:56` and `self_check.py` all degrade to a rule-based or
    unscored path and append a warning. That contract is load-bearing: a question is still
    answered when the model is unreachable, refuses, or emits something unparseable.

    It is also the contract most at risk in this migration. LangChain's `with_structured_output()`
    *raises* on a parse or validation failure, so adopting it naively converts nine fail-open call
    sites into nine 500s. Routing every caller through this function means the replacement is one
    body to rewrite and one set of tests to satisfy, rather than a behaviour change smeared across
    four node modules where it would be easy to miss one.

    The signature deliberately stays in this codebase's vocabulary — a prompt and a system string,
    the shape `LLM.structured` already takes — rather than the message list LangChain will want.
    Translating to messages is the *body's* job when it acquires a chat model. Pushing that
    vocabulary into the nodes now would spread the migration into the files this seam exists to
    protect.
    """
    return llm.structured(prompt, schema, system)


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


# Statuses that will not fix themselves inside a request: a bad key, a forbidden project, a model
# that does not exist. Retrying them burns five more paid calls per question for the same answer.
_FATAL_STATUSES = (401, 403, 404)


def _rejects_temperature(error: Exception) -> bool:
    """True for the 400 a model raises when it only supports its default temperature.

    Matched on the message because the API reports it as a generic `invalid_request_error`; the
    `param` field carries "temperature" but is not exposed uniformly across SDK error types. The
    status is checked first so an unrelated 400 cannot be read as this one.
    """
    return getattr(error, "status_code", None) == 400 and "temperature" in str(error).lower()


class OpenAILLM:
    """OpenAI client, holding the same never-raise contract as OllamaLLM.

    Two models, split along the Protocol's own seam. `complete()` writes the answer and has exactly
    one caller; `structured()` does the four judging stages — labelling a chunk, locating a
    supporting sentence, classifying a question, rewriting a query. Prose gets the stronger model
    because prose is what the reader sees; the judging work is extractive and does not need it.

    Nothing here raises. A rate limit, an expired key or a refusal all return "" or None, which is
    the same thing every node already handles as "no model" — so the pipeline degrades to returning
    passages rather than failing the request.
    """

    def __init__(
        self,
        model: str | None = None,
        judge_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        client: object | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.openai_model
        self.judge_model = judge_model or settings.openai_judge_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self._api_key = api_key if api_key is not None else settings.openai_api_key
        self._send_temperature = settings.openai_send_temperature
        self._probe_timeout = settings.openai_probe_timeout_seconds
        # Models that answered a temperature with a 400. Learned rather than configured, and held
        # per model so the answer model refusing does not unpin the judging model from 0.
        self._no_temperature: set[str] = set()
        # Set once a fatal status is seen, so /health stops claiming to work and the remaining
        # stages of the same question stop paying for calls that cannot succeed.
        self._known_bad = False

        if client is not None:
            self._client = client
            return

        import openai  # Imported here so the module still loads without the package installed.

        options: dict = {
            "api_key": self._api_key,
            "timeout": timeout or settings.llm_timeout_seconds,
            "max_retries": settings.openai_max_retries,
        }
        base = base_url if base_url is not None else settings.openai_base_url
        if base:
            options["base_url"] = base
        self._client = openai.OpenAI(**options)

    def available(self) -> bool:
        """Whether a generated answer is possible, answered without a network call.

        Deliberately not a request. `/health` is polled once a second by the readiness probe, every
        thirty by the Docker healthcheck, and twice per Streamlit rerun — for a hosted API each of
        those would be a rate-limited, billable round trip to answer a question that has no useful
        "reachable" answer anyway. What the caller actually wants to know is whether it will get
        prose or excerpts, and before a request that is "is a key configured".

        The gap this leaves — a key that is present but wrong — is closed by `warm()` at startup and
        by the sticky flag on the request path, rather than by probing on every poll.
        """
        return bool(self._api_key) and not self._known_bad

    def warm(self) -> None:
        """Verifies the key and the model id once, at boot.

        Off-Protocol and duck-typed by Services.warm(), which calls it unguarded — so this must
        swallow everything.

        Worth the one call: it turns a wrong key or a mistyped model into a single startup warning
        instead of five silently failing stages on every question. Its own short timeout with
        retries disabled, because the API is given 120s to become ready and a warm probe against a
        black-holed network would otherwise blow that and have start.sh replace a healthy process.
        """
        if not self._api_key:
            return
        try:
            self._client.with_options(
                timeout=self._probe_timeout, max_retries=0
            ).models.retrieve(self.model)
        except Exception as error:
            self._note_failure(error)
            logger.warning(
                "openai warm-up failed for model %r: %s — answers may fall back to excerpts",
                self.model,
                error,
            )

    def complete(self, prompt: str, system: str = "") -> str:
        sink = _token_sink.get()
        if sink is not None:
            return self._complete_streaming(prompt, system, sink)
        messages = self._messages(prompt, system)
        with tracing.llm_span(
            "generate", self.model, messages, provider="openai", **self._options(self.model)
        ) as call:
            try:
                response = self._create(self.model, messages=messages)
            except Exception as error:
                self._note_failure(error)
                logger.warning("openai completion failed: %s", error)
                return ""
            text = (self._content(response) or "").strip()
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
            "generate",
            self.model,
            messages,
            provider="openai",
            streamed=True,
            **self._options(self.model),
        ) as call:
            final = None
            try:
                sink("start", "")
                stream = self._create(
                    self.model,
                    messages=messages,
                    stream=True,
                    # Without this a streamed answer reports no tokens at all, which would make
                    # every streamed question invisible in the cost figures.
                    stream_options={"include_usage": True},
                )
                for chunk in stream:
                    # The usage chunk arrives last and carries an *empty* choices list, so
                    # indexing it unconditionally raises IndexError on the final chunk of every
                    # streamed answer — and never on the blocking path, where it cannot be seen.
                    choices = getattr(chunk, "choices", None) or []
                    if choices:
                        piece = getattr(choices[0].delta, "content", None) or ""
                        if piece:
                            parts.append(piece)
                            sink("token", piece)
                    # Prefer whichever chunk actually carries the counts over merely the last one,
                    # so a keepalive arriving afterwards cannot displace them.
                    if getattr(chunk, "usage", None) or final is None:
                        final = chunk
            except Exception as error:
                self._note_failure(error)
                logger.warning("openai streaming completion failed: %s", error)
            text = "".join(parts).strip()
            call.record(text, final)
            return text

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None:
        """Constrains decoding to the schema, then validates and retries once.

        Uses the judging model, not the answer model. Strict mode guarantees the *shape* of the
        reply; it says nothing about whether the content is true, which is why the callers still
        verify quotes against the source text themselves.
        """
        messages = self._messages(prompt, system)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": strict_json_schema(schema.model_json_schema()),
                "strict": True,
            },
        }
        for attempt in (1, 2):
            with tracing.llm_span(
                schema.__name__,
                self.judge_model,
                messages,
                provider="openai",
                schema=schema.__name__,
                attempt=attempt,
                **self._options(self.judge_model),
            ) as call:
                try:
                    response = self._create(
                        self.judge_model,
                        messages=messages,
                        response_format=response_format,
                    )
                except Exception as error:
                    self._note_failure(error)
                    logger.warning("openai structured call failed: %s", error)
                    return None

                choice = (getattr(response, "choices", None) or [None])[0]
                message = getattr(choice, "message", None)

                # A refusal is a decision, not a transient parse failure. Sampling again pays
                # twice for the same answer.
                refusal = getattr(message, "refusal", None)
                if refusal:
                    call.record(str(refusal), response)
                    logger.warning("openai refused %s: %s", schema.__name__, refusal)
                    return None

                content = getattr(message, "content", None) or ""
                call.record(content, response)

                # Truncated JSON raises JSONDecodeError below and so *looks* retryable, but a
                # retry hits the same limit. Named separately or the diagnosis becomes "the model
                # is bad at JSON" rather than "the answer did not fit".
                if getattr(choice, "finish_reason", None) == "length":
                    logger.warning(
                        "openai structured output for %s was truncated by the token limit",
                        schema.__name__,
                    )
                    return None

                try:
                    return schema.model_validate_json(content)
                except (ValidationError, json.JSONDecodeError) as error:
                    logger.warning(
                        "structured output invalid (attempt %d/2) for %s: %s",
                        attempt,
                        schema.__name__,
                        error,
                    )
        return None

    def _note_failure(self, error: Exception) -> None:
        """Demotes this client permanently on a status that cannot recover on its own.

        Matched on `status_code` rather than exception class so the SDK's exception hierarchy is not
        part of this module's contract — and so a test can raise a plain stand-in carrying a status.
        """
        if getattr(error, "status_code", None) in _FATAL_STATUSES:
            if not self._known_bad:
                logger.warning(
                    "openai returned %s; treating the provider as unavailable until restart",
                    getattr(error, "status_code", None),
                )
            self._known_bad = True

    def _content(self, response) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""
        return getattr(choices[0].message, "content", None) or ""

    def _messages(self, prompt: str, system: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": system}] if system else []
        return messages + [{"role": "user", "content": prompt}]

    def _options(self, model: str) -> dict:
        """No num_ctx or keep_alive equivalent: the context window is the model's own, and nothing
        is held resident for us.

        Per model, not per client: `openai_send_temperature=false` disables it everywhere, but a
        single model having rejected it only omits it for that model.
        """
        if not self._send_temperature or model in self._no_temperature:
            return {}
        return {"temperature": self.temperature}

    def _create(self, model: str, **kwargs):
        """One request, retried without temperature if that is what the model objected to.

        Which models accept an explicit temperature is not knowable in advance and changes as models
        are released, so it is learned from the first rejection instead of having to be configured
        correctly up front. The rejection is a 400 raised before any generation, so the retry costs
        nothing, and it happens once per model per process rather than once per call.
        """
        try:
            return self._client.chat.completions.create(
                model=model, **kwargs, **self._options(model)
            )
        except Exception as error:
            if model in self._no_temperature or not _rejects_temperature(error):
                raise
            logger.info("%s rejects an explicit temperature; omitting it for this model", model)
            self._no_temperature.add(model)
            return self._client.chat.completions.create(
                model=model, **kwargs, **self._options(model)
            )


class NullLLM:
    """Stands in when no model is reachable, so the graph degrades instead of failing.

    Keeps the pipeline usable when the provider is down or unconfigured, and lets the test suite
    run with no key and no local model.
    """

    def available(self) -> bool:
        return False

    def complete(self, prompt: str, system: str = "") -> str:
        return ""

    def structured(self, prompt: str, schema: type[Schema], system: str = "") -> Schema | None:
        return None


def get_llm() -> LLM:
    """The configured provider, or NullLLM if it cannot be used.

    Never raises and never falls back between providers. A misconfigured provider degrades to
    returning retrieved passages — the same behaviour every node already handles — rather than
    quietly billing a different backend than the one that was asked for.
    """
    settings = get_settings()
    provider = settings.llm_provider

    if provider == "none":
        # Said out loud, because "no provider" and "broken provider" produce identical symptoms
        # from the outside: passages instead of prose.
        logger.info("llm_provider is none: answers will be retrieved passages only")
        return NullLLM()

    if provider == "openai":
        if not settings.openai_api_key:
            logger.warning(
                "llm_provider is openai but no OPENAI_API_KEY is set — in the environment or in "
                ".env — so answers will be retrieved passages only"
            )
            return NullLLM()
        try:
            return OpenAILLM()
        except ImportError:
            logger.warning(
                "llm_provider is openai but the openai package is not installed "
                "(pip install -r requirements.txt); answers will be retrieved passages only"
            )
            return NullLLM()

    # Ollama is probed rather than assumed: it is a local process that may simply not be running,
    # and unlike a hosted API that question has a cheap, meaningful answer.
    llm = OllamaLLM()
    return llm if llm.available() else NullLLM()
