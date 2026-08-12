import json
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field
from transformers import AutoTokenizer

from app.nodes.chunking.chunk import Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.services.faiss_service import build_index

FIXTURE = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "kessel_point.json"
MODEL = "all-MiniLM-L6-v2"


@pytest.fixture(autouse=True, scope="session")
def never_call_anyone_from_the_test_suite():
    """The suite must not send anything to LangSmith or OpenAI, whatever this machine is configured
    to do.

    `Settings` reads `.env`, and `create_app` hands those settings to `tracing.configure` — so a
    developer with tracing enabled and a real key made the API tests upload their own traces.
    Observed doing exactly that, against a live endpoint, before this existed.

    The same hazard now has a bill attached. `get_llm()` is reachable from `Services.create()` and
    from `evaluation/sweep.py`, and reads the same `.env`, so a real `OPENAI_API_KEY` would make the
    suite spend money. Pinning the provider to "none" is what that setting exists for; the key is
    cleared as well so nothing can infer a provider from its presence.

    An environment variable outranks `.env` in pydantic-settings, so setting it here is enough to
    override the file for every test without any of them having to know. Note `get_settings()` is
    lru_cached, so this covers everything constructed after first test setup — which has always
    been true of the tracing half.

    The LangSmith key is cleared and the SDK's own answer asserted, rather than trusted. Since the
    migration this matters more, not less: langchain-core builds a run tree around *every* model
    call and every graph node, so a stray `LANGSMITH_TRACING` now leaks whole prompts on every
    question instead of the handful of spans the old hand-rolled client emitted.
    """
    import os

    os.environ["VOXSEARCH_ENABLE_TRACING"] = "false"
    os.environ["VOXSEARCH_LLM_PROVIDER"] = "none"
    for name in (
        "OPENAI_API_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING_V2",
    ):
        os.environ.pop(name, None)

    from langsmith.utils import tracing_is_enabled

    assert tracing_is_enabled() is False, (
        "the SDK still thinks tracing is on; something in the environment would upload prompts"
    )
    yield


@pytest.fixture
def anyio_backend():
    """Pins async tests to asyncio, for anyio's plugin rather than pytest-asyncio.

    anyio already ships a pytest11 plugin as a dependency of the stack, so a second async plugin
    would be a dependency bought for nothing.

    Overriding anyio's own fixture is what pins the backend. Its default parametrises over
    `get_available_backends()`, which today returns `('asyncio',)` only because trio is not
    installed — so the async test matrix is currently decided by what happens to be in the venv.
    trio is a plausible future transitive arrival, and the day it appears every async test would
    silently start running twice. Naming the backend here makes that a decision rather than a
    side effect.

    Nothing uses this yet. It lands with the pytest config so that Phase 1, which turns
    `ask_stream` into a coroutine, adds tests rather than infrastructure.
    """
    return "asyncio"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(f"sentence-transformers/{MODEL}")


@pytest.fixture(scope="session")
def kessel_segments() -> list[Segment]:
    payload = json.loads(FIXTURE.read_text())
    return [Segment(**item) for item in payload["segments"]]


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder(model_name=MODEL, device="cpu")


@pytest.fixture(scope="session")
def kessel_chunks(tokenizer, kessel_segments):
    return Chunker(tokenizer, size_tokens=64, overlap_tokens=13).chunk(kessel_segments)


@pytest.fixture(scope="session")
def kessel_index(embedder, kessel_chunks):
    vectors = embedder.encode_chunks(kessel_chunks)
    return build_index(kessel_chunks, vectors, embedder.model_name)


@pytest.fixture(scope="session")
def index_provider(kessel_index):
    def provide(content_id: str):
        if content_id != "kessel-point":
            raise KeyError(content_id)
        return kessel_index

    return provide


class RecordingFakeChat(BaseChatModel):
    """Stand-in for a real model: returns canned output and records what it was asked.

    A custom `BaseChatModel` rather than one of LangChain's fakes, because
    `GenericFakeChatModel.with_structured_output` and `FakeListChatModel.with_structured_output`
    both raise `NotImplementedError` — they guard on `type(self).bind_tools is
    BaseChatModel.bind_tools` — and structured output is four of this pipeline's five model calls.

    `handlers` maps a schema name to either a value or a callable receiving the rendered prompt, so
    one instance serves every stage of a single graph run. An unscripted schema returns None, which
    the nodes treat as "model unavailable" — a missing handler therefore shows up as a degraded
    pipeline rather than as an obvious failure.
    """

    completion: str = "A canned answer. [ch1 0:12]"
    handlers: dict = Field(default_factory=dict)
    calls: list[dict] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def model_copy(self, **kwargs):
        """One recorder, however it is reconfigured.

        `structured_or_none` re-points the model at the judging model and, on a resample, at a
        higher temperature — both via `model_copy`. A real copy would send the judging stages'
        recordings to an object the test never sees, so every `scripted_llm.prompts` assertion
        would silently observe only the completion. This double has no model name or temperature
        worth varying, so returning itself is both correct and what makes it observable.
        """
        return self

    def _record(self, messages, schema: str | None = None) -> str:
        system = next((m.text for m in messages if isinstance(m, SystemMessage)), "")
        prompt = next((m.text for m in messages if isinstance(m, HumanMessage)), "")
        self.calls.append({"prompt": prompt, "system": system, "schema": schema})
        return prompt

    # Back-compat views over `calls`. ~30 assertions across nine files read these, and retiring
    # them is a separate commit from changing what the double is.
    @property
    def prompts(self) -> list[str]:
        return [call["prompt"] for call in self.calls]

    @property
    def systems(self) -> list[str]:
        return [call["system"] for call in self.calls]

    @property
    def schemas(self) -> list[str]:
        return [call["schema"] for call in self.calls if call["schema"]]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._record(messages)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.completion))]
        )

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """Word-by-word, so `stream_mode="messages"` has real tokens to forward.

        Must yield `ChatGenerationChunk` wrapping an `AIMessageChunk`; a bare `AIMessage` fails
        pydantic validation. `on_llm_new_token` is what LangGraph's messages mode actually listens
        to — without the call the stream is silently empty and every token assertion fails on a
        change that looks unrelated.
        """
        self._record(messages)
        for word in self.completion.split(" "):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
            if run_manager is not None:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    def with_structured_output(self, schema, **kwargs):
        """Dispatches on the schema name so one instance serves all four schemas in one run.

        The name is read from a dict rather than a class because `structured_or_none` sends the
        `strict_json_schema` rewrite, not the Pydantic model — that rewrite is what keeps
        constraint keywords off the wire, and it carries the model's name in `title`.

        Returns the `include_raw=True` envelope the seam expects, with `parsed` as a plain dict:
        LangChain does not validate a dict schema, and having the double hand back an
        already-validated object would hide the seam's own `model_validate` step.
        """
        name = schema.get("title") if isinstance(schema, dict) else schema.__name__

        def respond(messages):
            prompt = self._record(messages, schema=name)
            handler = self.handlers.get(name)
            value = handler(prompt) if callable(handler) else handler
            return {
                "raw": AIMessage(content=""),
                "parsed": None if value is None else value.model_dump(),
                "parsing_error": None,
            }

        return RunnableLambda(respond)


def label_every_excerpt(label: str):
    """Builds a RelevanceVerdicts handler that assigns one label to every excerpt in the prompt."""
    from app.nodes.retrieval.relevance_score import ChunkVerdict, RelevanceVerdicts

    def handler(prompt: str):
        import re

        indices = [int(m) for m in re.findall(r"^(\d+)\. ", prompt, flags=re.MULTILINE)]
        excerpts = dict(re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.MULTILINE))
        return RelevanceVerdicts(
            verdicts=[
                ChunkVerdict(index=i, label=label, quote=excerpts.get(str(i), "") if label == "answers" else "")
                for i in indices
            ]
        )

    return handler


def classify_like_the_rules(prompt: str):
    """A QueryClassification handler that agrees with the rule-based classifier.

    Delegating to the regexes rather than returning a fixed label keeps the stand-in behaving like a
    competent model across every query a test throws at it — a summary question still widens top_k,
    a factual one still narrows it — so tests assert on the pipeline rather than on a canned answer.
    """
    from app.graphs.states import new_query_state
    from app.nodes.retrieval.query_analysis import QueryClassification, analyse_query

    question = prompt.split("Question:", 1)[-1].strip()
    ruled = analyse_query(new_query_state(question, "b"))
    return QueryClassification(
        reason="scripted stand-in", query_type=ruled["query_type"], query_scope=ruled["query_scope"]
    )


@pytest.fixture
def scripted_llm():
    """A stand-in that answers every stage, so the happy path flows end to end.

    Needs a handler per schema the enabled nodes use: an unscripted schema returns None, which the
    nodes correctly treat as "model unavailable" and record as an error — so a missing handler shows
    up as a degraded pipeline rather than as an obvious test failure.
    """
    return RecordingFakeChat(
        handlers={
            "RelevanceVerdicts": label_every_excerpt("answers"),
            "QueryClassification": classify_like_the_rules,
        }
    )


@pytest.fixture(scope="session")
def query_graph(embedder, index_provider):
    """Built with no LLM, so it exercises the degraded path."""
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(embedder, index_provider)


@pytest.fixture
def answering_graph(embedder, index_provider, scripted_llm):
    from app.graphs.query_graph import build_query_graph

    return build_query_graph(embedder, index_provider, llm=scripted_llm), scripted_llm


@pytest.fixture(scope="session")
def late_start_graph(embedder):
    """A content whose first chunk starts at 10s, so until_time_seconds below that excludes
    everything. The Kessel fixture cannot reach a zero cutoff because its first chunk
    starts at 0.0."""
    from app.graphs.query_graph import build_query_graph
    from app.nodes.chunking.chunk import Chunk

    chunks = [
        Chunk("the keeper trimmed the wick", 1, 10.0, 14.0, 6, 0),
        Chunk("the ship struck the outer shoal", 2, 20.0, 24.0, 7, 1),
    ]
    index = build_index(chunks, embedder.encode([c.text for c in chunks]), embedder.model_name)
    return build_query_graph(embedder, lambda content_id: index)
