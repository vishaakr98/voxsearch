"""Tests for the Ollama client, with the network stubbed.

The streaming path matters more than it looks: the answer a reader watches arrive has to be the
same string every node downstream sees, or verification would audit text the reader never saw.
"""

from types import SimpleNamespace

from app.services.llm_service import OllamaLLM, streaming_to


def message(content: str):
    return SimpleNamespace(message=SimpleNamespace(content=content))


class FakeClient:
    """Stands in for ollama.Client, recording how it was called."""

    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(message(chunk) for chunk in self.chunks)
        return message("".join(self.chunks))


def build(chunks: list[str]) -> tuple[OllamaLLM, FakeClient]:
    llm = OllamaLLM()
    client = FakeClient(chunks)
    llm._client = client
    return llm, client


def test_completion_is_not_streamed_unless_someone_is_watching():
    llm, client = build(["one ", "two"])
    assert llm.complete("q") == "one two"
    assert client.calls[0].get("stream") is not True


def test_streaming_produces_the_same_answer_as_blocking():
    """Downstream nodes — including the self-check that can reject the answer — must not be able
    to tell the difference."""
    llm, _ = build(["The keeper ", "served ", "thirty-one years."])
    blocking = llm.complete("q")

    seen: list[tuple[str, str]] = []
    llm, _ = build(["The keeper ", "served ", "thirty-one years."])
    with streaming_to(lambda kind, text: seen.append((kind, text))):
        streamed = llm.complete("q")

    assert streamed == blocking == "The keeper served thirty-one years."
    assert [text for kind, text in seen if kind == "token"] == [
        "The keeper ",
        "served ",
        "thirty-one years.",
    ]


def test_each_generation_announces_itself():
    """An answer that fails verification is regenerated. Without a marker the reader would see the
    replacement appended to the draft it replaced."""
    llm, _ = build(["a ", "b"])
    seen = []
    with streaming_to(lambda kind, text: seen.append(kind)):
        llm.complete("first")
        llm.complete("second")

    assert seen.count("start") == 2


def test_the_sink_is_removed_when_the_block_ends():
    llm, client = build(["x"])
    with streaming_to(lambda kind, text: None):
        llm.complete("q")
    llm.complete("q")

    assert client.calls[0].get("stream") is True
    assert client.calls[1].get("stream") is not True


def test_a_stream_that_breaks_midway_keeps_what_arrived():
    """A truncated answer is worth more than none: the reader has already seen it, and the
    verification step will judge what is actually there."""

    class Broken(FakeClient):
        def chat(self, **kwargs):
            def generate():
                yield message("partial ")
                raise RuntimeError("connection reset")

            self.calls.append(kwargs)
            return generate()

    llm = OllamaLLM()
    llm._client = Broken([])
    with streaming_to(lambda kind, text: None):
        assert llm.complete("q") == "partial"
