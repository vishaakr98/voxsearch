"""The model layer: one provider, reached through LangChain's chat-model interface.

Two contracts hold this module together, and both predate the LangChain migration.

**Nothing here raises.** A rate limit, an expired key, a refusal or a malformed reply all come
back as `""` or `None`, which is what every node already treats as "no model" — so a broken
provider degrades to returning retrieved passages rather than failing the request. `BaseChatModel`
raises on all of those, so `complete_or_empty` and `structured_or_none` are where that contract is
re-established, and they are the only two functions a node is allowed to call.

**A resample is only worth paying for when it could plausibly differ.** The retry ladder below
runs the second attempt at a higher temperature, because the first one was at 0.0 and re-sending
an identical request to a deterministic sampler cannot succeed where it already failed. Failures
that a resample cannot fix — a refusal, a truncation, a dead connection — stop after one call.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Sequence, TypeVar

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ValidationError

from app.config import get_settings

logger = logging.getLogger(__name__)

Schema = TypeVar("Schema", bound=BaseModel)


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


class UnavailableChatModel(BaseChatModel):
    """Stands in when no model is configured, so the graph degrades instead of failing.

    A chat model rather than a sentinel, so nothing downstream has to test for it. `generate`
    sees an empty answer and returns excerpts; the judging stages see None and fall back to their
    rule-based paths. Both of those branches already existed for an unreachable provider — this
    class only changes what triggers them.

    Its `with_structured_output` is overridden because the inherited one would try to bind tools
    to a model that cannot call any, and because the nodes need None rather than an exception.
    """

    @property
    def _llm_type(self) -> str:
        return "unavailable"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        return RunnableLambda(lambda _: None)


def llm_available(model: BaseChatModel) -> bool:
    """Whether a generated answer is possible, answered without a network call.

    Deliberately not a request. `/health` is polled once a second by the readiness probe, every
    thirty by the Docker healthcheck, and twice per Streamlit rerun — against a hosted API each of
    those would be a billable round trip to answer a question it cannot usefully answer anyway.
    What the caller wants to know is whether it will get prose or excerpts, and before a request
    that is "is a key configured", which `get_llm` has already decided.
    """
    return not isinstance(model, UnavailableChatModel)


# Model names that answered an explicit temperature with a 400. Learned rather than configured:
# which models accept one is not knowable in advance and changes as models are released, so it is
# discovered from the first rejection instead of having to be got right up front. The rejection is
# raised before any generation, so the retry costs nothing, and it is paid once per model per
# process rather than once per call. `openai_send_temperature=false` is the blunt version of this
# for someone who already knows.
_NO_TEMPERATURE: set[str] = set()


def _rejects_temperature(error: Exception) -> bool:
    """True for the 400 a model raises when it only supports its default temperature.

    Matched on the message because the API reports it as a generic `invalid_request_error`. The
    status is checked first so an unrelated 400 cannot be read as this one. Both attribute spellings
    are tried: the SDK exposes `status_code`, and a wrapper may re-raise carrying only `status`.
    """
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    return status == 400 and "temperature" in str(error).lower()


def _settled(model: BaseChatModel) -> BaseChatModel:
    """Drops the temperature up front for a model already known to refuse one."""
    name = getattr(model, "model_name", None)
    if name and name in _NO_TEMPERATURE and getattr(model, "temperature", None) is not None:
        return model.model_copy(update={"temperature": None})
    return model


def _retry_without_temperature(model: BaseChatModel, error: Exception) -> BaseChatModel | None:
    """The same model with no temperature, or None if that is not what went wrong."""
    if not _rejects_temperature(error):
        return None
    name = getattr(model, "model_name", None)
    if getattr(model, "temperature", None) is None:
        return None
    if name:
        logger.info("%s rejects an explicit temperature; omitting it for this model", name)
        _NO_TEMPERATURE.add(name)
    return model.model_copy(update={"temperature": None})


def _messages(prompt: str, system: str) -> list[BaseMessage]:
    """The role split is part of the prompt contract.

    Concatenating the two into a single human message renders differently to the model, and every
    measured number in this project assumes today's rendering.
    """
    head: list[BaseMessage] = [SystemMessage(content=system)] if system else []
    return head + [HumanMessage(content=prompt)]


def complete_or_empty(model: BaseChatModel, prompt: str, system: str = "") -> str:
    """Prose, or an empty string if the model could not produce any.

    The empty string is load-bearing: `generate` reads it as "no model" and returns retrieved
    excerpts with a notice, which is the degraded path the whole pipeline is built around.
    """
    messages = _messages(prompt, system)
    model = _settled(model)
    try:
        message = model.invoke(messages)
    except Exception as error:  # noqa: BLE001 - a failed answer degrades, it does not 500
        cooler = _retry_without_temperature(model, error)
        if cooler is None:
            logger.warning("completion failed: %s", error)
            return ""
        try:
            message = cooler.invoke(messages)
        except Exception as retried:  # noqa: BLE001
            logger.warning("completion failed: %s", retried)
            return ""
    return (message.text or "").strip()


def _judging(model: BaseChatModel, temperature: float | None = None) -> BaseChatModel:
    """The same client, pointed at the judging model.

    `model_copy` rather than a fresh construction because it preserves everything the caller
    configured — including an injected client, which is what lets the tests drive this whole path
    without a network. A test double that is not a ChatOpenAI simply keeps its own behaviour: it
    has no `model_name` worth changing and serves every role itself.
    """
    settings = get_settings()
    changes: dict[str, Any] = {}
    if hasattr(model, "model_name"):
        changes["model_name"] = settings.openai_judge_model
    if temperature is not None and hasattr(model, "temperature"):
        changes["temperature"] = temperature
    if not changes:
        return model
    try:
        return model.model_copy(update=changes)
    except Exception:  # noqa: BLE001 - a double that cannot be copied still works as itself
        return model


def _structured_runnable(model: BaseChatModel, schema: type[Schema]) -> Runnable:
    """The runnable for one structured call.

    Three deliberate choices here, each guarding a different silent regression:

    `method="json_schema"` is passed explicitly because the default may be tool calling, which on
    OpenAI is a different and *non-strict* mechanism — a behaviour change wearing a refactor's
    clothes.

    The schema is our own `strict_json_schema` rewrite rather than the Pydantic class. Handing the
    class over delegates the rewrite to the OpenAI SDK, which promotes defaulted fields to
    required exactly as we do but leaves `minLength`, `pattern`, `minimum`, `minItems` and the
    rest in place — and strict mode rejects those. None of today's four schemas carries one, so
    the two agree right now; the first schema that adds a `Field(min_length=...)` would be
    rejected by the API with nothing in the test suite to catch it.

    `include_raw=True` because two of the three no-retry guards read the message rather than an
    exception: a refusal arrives in `additional_kwargs`, and a truncation is only visible as
    `finish_reason == "length"`. Without the raw message both look like ordinary parse failures
    and get resampled, which is precisely the wasted spend this ladder exists to avoid.
    """
    return model.with_structured_output(
        strict_json_schema(schema.model_json_schema()),
        method="json_schema",
        strict=True,
        include_raw=True,
    )


def _attempt(
    model: BaseChatModel, schema: type[Schema], messages: Sequence[BaseMessage]
) -> tuple[Schema | None, bool]:
    """One call. Returns the parsed schema (or None) and whether a resample could plausibly help.

    The exception handling is written out rather than delegated to `with_fallbacks` because a
    fallback routes on exception *type* and then hides the exception. Two different 400s arrive
    here — "this model will not take a temperature", which is fixed by dropping the field and
    costs nothing, and everything else, which is not retryable at all — and telling them apart
    requires the error object itself.
    """
    model = _settled(model)
    try:
        result = _structured_runnable(model, schema).invoke(messages)
    except Exception as error:  # noqa: BLE001 - a failed judgement degrades, it does not 500
        cooler = _retry_without_temperature(model, error)
        if cooler is None:
            # The connection that just failed will fail again; a resample only doubles the bill.
            logger.warning("structured call for %s failed: %s", schema.__name__, error)
            return None, False
        try:
            result = _structured_runnable(cooler, schema).invoke(messages)
        except Exception as retried:  # noqa: BLE001
            logger.warning("structured call for %s failed: %s", schema.__name__, retried)
            return None, False

    if not isinstance(result, dict):
        # `UnavailableChatModel` answers None by design, and there is nothing to resample.
        return None, False

    raw = result.get("raw")
    if getattr(raw, "additional_kwargs", None) and raw.additional_kwargs.get("refusal"):
        logger.warning(
            "model refused %s: %s", schema.__name__, raw.additional_kwargs["refusal"]
        )
        return None, False

    if (getattr(raw, "response_metadata", None) or {}).get("finish_reason") == "length":
        # Truncated output *looks* retryable — it fails to parse like any malformed reply — but a
        # retry hits the same token limit. Named separately so the diagnosis stays "the answer did
        # not fit" rather than "the model is bad at JSON".
        logger.warning("structured output for %s was truncated by the token limit", schema.__name__)
        return None, False

    parsed = result.get("parsed")
    if parsed is None:
        logger.warning(
            "structured output for %s did not parse: %s", schema.__name__, result.get("parsing_error")
        )
        return None, True

    # A dict schema constrains the wire format but does not validate: LangChain hands back
    # whatever JSON arrived. The Pydantic check is what turns a well-formed reply that does not
    # match the schema into a retryable failure rather than a bad object handed to a node.
    try:
        return schema.model_validate(parsed), False
    except ValidationError as error:
        logger.warning("structured output for %s failed validation: %s", schema.__name__, error)
        return None, True


def structured_or_none(
    model: BaseChatModel, schema: type[Schema], prompt: str, system: str = ""
) -> Schema | None:
    """The one place that owns "ask for structured output, or get None".

    Every LLM node fails open on None rather than raising — `query_analysis.py`,
    `relevance_score.py`, `requery.py` and `self_check.py` all degrade to a rule-based or unscored
    path and append a warning. That contract is load-bearing: a question is still answered when
    the model is unreachable, refuses, or emits something unparseable. `with_structured_output`
    raises instead, so routing every caller through here means the fail-open behaviour is one body
    to maintain rather than four that can drift.

    The second attempt runs at a higher temperature. That is the whole point of the ladder and it
    replaces a real bug: the previous implementation re-sent byte-identical messages at
    temperature 0.0, so the retry could not possibly succeed where the first attempt had failed —
    it only ever doubled the bill. LangChain's `with_retry()` would have reproduced that exactly;
    only a differently-configured second sample fixes it.

    Expressed as a loop rather than `with_fallbacks` between the two samples, because
    `with_fallbacks` routes on exception *type* and three of the four stop conditions are not
    exception types at all: a refusal and a truncation both arrive as a *successful* response, and
    a temperature rejection needs the error object to be told apart from any other 400.
    `with_retry()` would have been worse than useless here — it re-invokes the identical runnable,
    which is exactly the bug being fixed.
    """
    messages = _messages(prompt, system)
    ladder = (
        _judging(model),
        _judging(model, temperature=get_settings().llm_resample_temperature),
    )
    for candidate in ladder:
        value, retry = _attempt(candidate, schema, messages)
        if value is not None or not retry:
            return value
    return None


def get_llm() -> BaseChatModel:
    """The configured provider, or `UnavailableChatModel` if it cannot be used.

    Never raises and never falls back to a different provider. A misconfigured one degrades to
    returning retrieved passages — the behaviour every node already handles — rather than quietly
    billing a backend nobody asked for.

    Boot must succeed without a key. A missing key is a degraded service, not a failed start.
    """
    settings = get_settings()

    if settings.llm_provider == "none":
        # Said out loud, because "no provider" and "broken provider" produce identical symptoms
        # from the outside: passages instead of prose.
        logger.info("llm_provider is none: answers will be retrieved passages only")
        return UnavailableChatModel()

    if not settings.openai_api_key:
        logger.warning(
            "llm_provider is openai but no OPENAI_API_KEY is set — in the environment or in "
            ".env — so answers will be retrieved passages only"
        )
        return UnavailableChatModel()

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning(
            "llm_provider is openai but langchain-openai is not installed "
            "(pip install -r requirements.txt); answers will be retrieved passages only"
        )
        return UnavailableChatModel()

    options: dict[str, Any] = {
        "model": settings.openai_model,
        "api_key": settings.openai_api_key,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.openai_max_retries,
        # Newer models accept only their own default and reject an explicit temperature with a
        # 400. None omits the field entirely rather than sending a value the model will refuse.
        "temperature": settings.llm_temperature if settings.openai_send_temperature else None,
    }
    if settings.openai_base_url:
        options["base_url"] = settings.openai_base_url
    return ChatOpenAI(**options)
