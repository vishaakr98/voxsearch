"""The agent loop: `START -> agent <-> tools -> spoiler_postcondition -> END`.

Assembles what `agent_tools.py` built into a graph that can actually run. The safety design lives
there; this file is about the two things a loop adds — **termination** and **a terminal that
cannot be skipped**.

**The loop must be bounded by design, not by exhaustion.** `tools_condition` routes purely on
whether the last message carries `tool_calls` and has no budget concept, and `recursion_limit`
defaults to 10007, so an agent that keeps searching is bounded only by wall clock and spend against
a paid API. The budget-first router replaces it, checking the budget *before* the tool calls for
the same reason `route_on_context` checks the retry budget before the chunk count: checked second,
one more call escapes on every pass.

**At budget the agent degrades, never returns.** Routing to a bare `END` would ship an answer that
skipped its guards. It goes to `disclaim` — the same terminal the requery loop uses when it gives
up — and then through `spoiler_postcondition` like every other answering path.

**The first hop is forced.** `bind_tools(..., tool_choice=...)` makes the model search at least
once, because the failure this phase most needs to prevent is not a bad search, it is *no search*:
a model answering from parametric memory produces a fluent, uncited, ungrounded answer about a
recording it half-remembers, which is exactly what `no_content` and the citation system exist to
stop. Forcing hop one also makes `no_tool_call_rate` measure second-and-later hops, which is the
interesting number.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated, Any, NotRequired, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.config import get_settings
from app.graphs.agent_tools import (
    CONTINUE,
    DONE,
    EXHAUSTED,
    ListenerScope,
    build_tools,
    chunks_from_messages,
    count_tool_calls,
    route_on_tool_budget,
)
from app.graphs.query_graph import DISCLAIMER
from app.services.faiss_service import assert_within_permitted_region

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You answer questions about audio content using only what the tools return.

Rules:
- Search before answering. Never answer from memory about the recording.
- Use only information the tools gave you. Never add outside knowledge.
- Cite the excerpt marker, for example [ch2 1:32], after each claim you make.
- If the tools return nothing useful, say exactly that and stop.
- Do not speculate about what happens later in the recording.
- Be concise and answer the question that was asked."""


class AgentState(TypedDict):
    """Messages plus the identity the postcondition needs.

    The listener's bounds are duplicated here *for the postcondition only* — the tools never read
    them from state, they read `runtime.context`. Keeping the security-critical copy immutable and
    the reporting copy in state is deliberate: a node can write to state, and a node must not be
    able to widen what the guard checks against.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    content_id: str
    until_chapter: int
    until_time_seconds: float
    answer: NotRequired[str]
    tool_calls_used: NotRequired[int]
    disclaimed: NotRequired[bool]


def make_agent(model: BaseChatModel, tools: Sequence[Any], force_first_search: bool = True):
    def agent(state: AgentState) -> dict:
        used = count_tool_calls(state["messages"])
        # `tool_choice="any"` only on the first hop. Leaving it on would make the agent unable to
        # ever stop searching, which is a livelock wearing a safety feature's clothes.
        if force_first_search and used == 0:
            bound = model.bind_tools(tools, tool_choice="any")
        else:
            bound = model.bind_tools(tools)

        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]

        try:
            reply = bound.invoke(messages)
        except Exception as error:  # noqa: BLE001 - the fail-open contract holds here too
            logger.warning("agent call failed: %s", error)
            return {"messages": [], "answer": ""}
        return {"messages": [reply], "answer": reply.text or "", "tool_calls_used": used}

    return agent


def make_route(max_tool_calls: int):
    def route(state: AgentState) -> str:
        return route_on_tool_budget(state["messages"], max_tool_calls)

    return route


def disclaim(state: AgentState) -> dict:
    """Budget exhausted. Ships what there is, flagged, rather than returning nothing.

    The same shape as the requery loop's give-up: refusing outright discards a partly-correct
    answer, and asserting it unqualified misrepresents how it was reached.
    """
    logger.info("agent exhausted its tool budget; answering with a disclaimer")
    return {
        "answer": f"{state.get('answer', '')}\n\n{DISCLAIMER}",
        "disclaimed": True,
    }


def make_spoiler_postcondition(index_provider):
    def spoiler_postcondition(state: AgentState) -> dict:
        """The terminal assertion, over the evidence that actually reached the answer.

        On this path that evidence is in `ToolMessage.artifact`, not `context_chunks` — the agent
        never runs `context_assembly`. A version reading `context_chunks` would assert over an
        empty list here and pass, on precisely the path it exists to guard.
        """
        assert_within_permitted_region(
            index_provider(state["content_id"]),
            chunks_from_messages(state["messages"]),
            until_chapter=state.get("until_chapter", 0),
            until_time_seconds=state.get("until_time_seconds", 0.0),
        )
        return {"tool_calls_used": count_tool_calls(state["messages"])}

    return spoiler_postcondition


def build_agent_graph(
    model: BaseChatModel,
    index_provider,
    embedder,
    max_tool_calls: int | None = None,
    force_first_search: bool = True,
):
    """Compiles the agent path. `ListenerScope` is passed per-invoke as run context, never in state."""
    settings = get_settings()
    budget = settings.max_tool_calls if max_tool_calls is None else max_tool_calls
    tools = build_tools()

    graph = StateGraph(AgentState, context_schema=ListenerScope)
    graph.add_node("agent", make_agent(model, tools, force_first_search))
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("disclaim", disclaim)
    graph.add_node("spoiler_postcondition", make_spoiler_postcondition(index_provider))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        make_route(budget),
        # EXHAUSTED goes to a degraded terminal, never to END. An agent that ran out of searches
        # has not finished, it has stopped.
        {CONTINUE: "tools", EXHAUSTED: "disclaim", DONE: "spoiler_postcondition"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("disclaim", "spoiler_postcondition")
    graph.add_edge("spoiler_postcondition", END)
    return graph.compile()


def scope_for(index, embedder, until_chapter: int = 0, until_time_seconds: float = 0.0):
    return ListenerScope(
        index=index,
        embedder=embedder,
        until_chapter=until_chapter,
        until_time_seconds=until_time_seconds,
    )
