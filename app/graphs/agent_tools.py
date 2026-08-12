"""Model-driven retrieval, with the spoiler guarantee arranged so the model cannot reach it.

The pipeline graph decides *for* the model when and how to search. This lets the model decide, and
the whole design question is what that costs the one property the product cannot lose. A listener
three chapters into a recording must not be told what happens in chapter nine, and here the thing
choosing what to retrieve is the same thing that would like to answer well.

**Four layers, all required. Each assumes the ones above it have failed.**

1. **The cutoff is never a tool argument.** No tool signature mentions it, so it cannot appear in
   model-generated JSON — there is no string the model can emit that widens its own permission. A
   parameter typed `ToolRuntime` is stripped from the schema the model is shown; verified, not
   assumed (`search_transcript.args` reports `['query', 'top_k']`).
2. **It lives in immutable run context, not state.** `runtime.context` is set once at invoke and is
   a frozen dataclass. State is writable by any node and, in a graph carrying `messages`, is
   indirectly influenced by model output — putting a security boundary in a mutable channel means
   the thing being constrained can write to the constraint. `InjectedState` would do exactly that.
   `InjectedStore` is wrong for a different reason: the cutoff is per-request, not persisted.
3. **Enforcement stays inside `ContentIndex.search`**, which derives the permitted region itself
   from the raw bounds. No overload accepts a caller-supplied cutoff or selector, so a tool cannot
   pass a wider one even by mistake. `look_up_chapter` clamps and **returns the clamped value**, so
   the model cannot narrate a chapter it was not given.
4. **`spoiler_postcondition` asserts over the evidence that actually reached the answer** — which
   on this path lives in `ToolMessage.artifact`, because the agent never runs `context_assembly`.
   A version reading only `context_chunks` would assert over an empty list on precisely the path it
   exists to guard, and pass.

The artifact channel is not decoration. `response_format="content_and_artifact"` means the rendered
string reaches the model and the structured chunk records do not — so `position` can ride along for
layer 4 and the evaluation harness without entering the prompt or the token budget.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime

from app.nodes.generation.context_assembly import header
from app.services.faiss_service import ContentIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ListenerScope:
    """Everything the tools may know about who is asking. **Frozen on purpose.**

    Run-scoped and immutable: set once at `invoke(..., context=...)` and unreachable from anything
    the model writes. `index` is here rather than looked up inside the tool so a tool cannot choose
    which recording to search — the caller has already decided, and content identity is as much a
    permission boundary as the cutoff is.
    """

    index: ContentIndex
    embedder: Any
    until_chapter: int = 0
    until_time_seconds: float = 0.0


def build_tools(default_top_k: int = 5):
    """The three tools, closed over nothing the model can influence.

    Built by a factory rather than declared at module scope so `default_top_k` stays configurable
    without becoming a tool argument the model could inflate to widen its own search.
    """

    @tool(response_format="content_and_artifact")
    def search_transcript(
        query: str, runtime: ToolRuntime[ListenerScope], top_k: int = default_top_k
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search the recording's transcript for passages relevant to a query.

        Returns numbered excerpts with their chapter and timestamp markers.
        """
        scope = runtime.context
        # Raw bounds, never a computed cutoff: `search` is the only place allowed to derive the
        # permitted region, so there is no widened value a caller could pass even by accident.
        hits = scope.index.search(
            scope.embedder.encode([query])[0],
            # Clamped so a model cannot widen its own search by asking for a thousand.
            top_k=max(1, min(top_k, 20)),
            until_chapter=scope.until_chapter,
            until_time_seconds=scope.until_time_seconds,
        )
        records = [
            {
                "text": hit.chunk.text,
                "chapter_id": hit.chunk.chapter_id,
                "start_time": hit.chunk.start_time,
                "end_time": hit.chunk.end_time,
                "chunk_index": hit.chunk.chunk_index,
                "score": hit.score,
                "position": hit.position,
            }
            for hit in hits
        ]
        if not records:
            return "No passages found within what the listener has heard so far.", []
        rendered = "\n\n".join(
            f"{index}. {header(record)} {record['text']}" for index, record in enumerate(records, 1)
        )
        return rendered, records

    @tool(response_format="content_and_artifact")
    def look_up_chapter(
        chapter: int, runtime: ToolRuntime[ListenerScope]
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return the passages belonging to one chapter of the recording."""
        scope = runtime.context
        # Clamped *and the clamp is reported*. Returning chapter 3's text under the heading the
        # model asked for would let it narrate "in chapter nine..." over passages from chapter
        # three — accurate content, fabricated provenance.
        requested = chapter
        if scope.until_chapter:
            chapter = min(chapter, scope.until_chapter)

        records = [
            {
                "text": chunk.text,
                "chapter_id": chunk.chapter_id,
                "start_time": chunk.start_time,
                "end_time": chunk.end_time,
                "chunk_index": chunk.chunk_index,
                "score": 0.0,
                "position": position,
            }
            for position, chunk in enumerate(scope.index.chunks)
            if chunk.chapter_id == chapter
            and scope.index.permits(position, scope.until_chapter, scope.until_time_seconds)
        ]
        note = "" if requested == chapter else (
            f" (chapter {requested} is beyond what the listener has heard; "
            f"showing chapter {chapter} instead)"
        )
        if not records:
            return f"Chapter {chapter} is not available to this listener.{note}", []
        rendered = f"Chapter {chapter}{note}:\n\n" + "\n\n".join(
            f"{header(record)} {record['text']}" for record in records
        )
        return rendered, records

    @tool
    def get_listener_progress(runtime: ToolRuntime[ListenerScope]) -> str:
        """How far into the recording the listener has got."""
        scope = runtime.context
        if not scope.until_chapter and not scope.until_time_seconds:
            return "The listener has finished the recording; everything is available."
        parts = []
        if scope.until_chapter:
            parts.append(f"chapter {scope.until_chapter}")
        if scope.until_time_seconds:
            parts.append(f"{scope.until_time_seconds:.0f} seconds in")
        return "The listener has reached " + " and ".join(parts) + "."

    return [search_transcript, look_up_chapter, get_listener_progress]


def chunks_from_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Every chunk record the tools returned, recovered from the message history.

    **This is what makes layer 4 work on the agent path.** `spoiler_postcondition` was written
    against `context_chunks`, which `context_assembly` writes — and the agent never runs it. Its
    evidence is in `ToolMessage.artifact` instead, so without this the postcondition asserts over an
    empty list and passes on exactly the path it exists to guard.

    Read from the artifact rather than by re-parsing the rendered text: the artifact is the exact
    record, and recovering `position` from a formatted string would be a guess.
    """
    found: list[dict[str, Any]] = []
    for message in messages:
        artifact = getattr(message, "artifact", None)
        if isinstance(artifact, list):
            found.extend(item for item in artifact if isinstance(item, dict) and "position" in item)
    return found


CONTINUE = "continue"
EXHAUSTED = "exhausted"
DONE = "done"


def count_tool_calls(messages: Sequence[BaseMessage]) -> int:
    """How many tool calls the model has asked for so far, across every turn of the loop."""
    return sum(len(getattr(m, "tool_calls", None) or []) for m in messages)


def route_on_tool_budget(messages: Sequence[BaseMessage], max_tool_calls: int) -> str:
    """Budget first, then whether the model wants another tool. **The order is the point.**

    `tools_condition` routes purely on whether the last message carries `tool_calls`. It has no
    budget concept, and `recursion_limit` defaults to 10007, so an agent that keeps searching is
    bounded only by wall clock and spend — against a paid API, per question.

    This mirrors `route_on_context`, which checks the retry budget *before* the chunk count for
    exactly the same reason: an exhausted loop must terminate by design rather than by running out
    of something. Checking the budget second would let one more call through on every pass.

    At budget the caller routes to a degraded terminal — `disclaim` or `no_content` — never to a
    bare END. An agent that has run out of searches has not finished; it has stopped, and an answer
    that skipped its guards must say so.
    """
    if count_tool_calls(messages) >= max_tool_calls:
        return EXHAUSTED
    last = messages[-1] if messages else None
    return CONTINUE if getattr(last, "tool_calls", None) else DONE
