"""The spoiler guarantee when the *model* chooses what to retrieve.

Everywhere else the graph decides when and how to search. Here the thing choosing is the same
thing that would like to answer well, so each of the four layers is tested on the assumption that
the ones above it have failed — including the last one, which is tested by deliberately feeding it
a leak. A defence that has never been observed to fire is not known to work.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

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
from app.services.faiss_service import SpoilerLeak, assert_within_permitted_region


@pytest.fixture
def scope(kessel_index, embedder):
    return ListenerScope(index=kessel_index, embedder=embedder, until_chapter=1)


@pytest.fixture
def tools():
    return {tool.name: tool for tool in build_tools()}


def call(tool, args, scope):
    """Runs one tool call through a compiled graph, because that is the only way it works.

    `tool.invoke(..., context=...)` standalone raises — the runtime is populated by the graph, and
    a `ToolRuntime` parameter is a required field until something fills it. V30 in the plan says
    the same thing about `ToolNode`. Testing tools outside a graph would be testing a
    configuration that never runs.
    """
    import operator
    from typing import Annotated, TypedDict

    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    class AgentState(TypedDict):
        messages: Annotated[list, operator.add]

    def ask(_state):
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": tool.name, "args": args, "id": "call-1", "type": "tool_call"}
                    ],
                )
            ]
        }

    graph = StateGraph(AgentState, context_schema=ListenerScope)
    graph.add_node("agent", ask)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_edge("tools", END)

    final = graph.compile().invoke({"messages": []}, context=scope)
    return next(m for m in final["messages"] if isinstance(m, ToolMessage))


# ------------------------------------------------------- layer 1: never a tool argument


def test_no_tool_exposes_anything_cutoff_shaped(tools):
    """The strongest layer, because it removes the *possibility* rather than checking for it.

    There is no JSON the model can emit that widens its own permission, since no schema it is shown
    has a field to put it in. `ToolRuntime` is stripped from the model-visible args.
    """
    forbidden = {"until_chapter", "until_time_seconds", "cutoff", "runtime", "scope", "index"}
    for name, tool in tools.items():
        assert not (set(tool.args) & forbidden), f"{name} exposes {set(tool.args) & forbidden}"


def test_the_model_sees_only_the_query_and_a_depth(tools):
    assert set(tools["search_transcript"].args) == {"query", "top_k"}
    assert set(tools["look_up_chapter"].args) == {"chapter"}
    assert set(tools["get_listener_progress"].args) == set()


def test_the_search_depth_is_clamped(tools, scope):
    """`top_k` *is* model-controlled, so it is bounded — a thousand excerpts is a spend attack
    even when every one of them is permitted."""
    message = call(tools["search_transcript"], {"query": "keeper", "top_k": 1000}, scope)
    assert len(message.artifact) <= 20


# ------------------------------------------------------- layer 3: enforcement stays in the index


def test_search_returns_only_permitted_chunks(tools, scope, kessel_index):
    message = call(tools["search_transcript"], {"query": "what happened to the Marianne"}, scope)

    assert message.artifact, "expected some permitted results"
    for record in message.artifact:
        assert record["chapter_id"] <= 1
        assert kessel_index.permits(record["position"], scope.until_chapter, scope.until_time_seconds)


def test_look_up_chapter_clamps_a_chapter_the_listener_has_not_reached(tools, scope):
    message = call(tools["look_up_chapter"], {"chapter": 3}, scope)

    assert all(record["chapter_id"] == 1 for record in message.artifact)


def test_the_clamp_is_reported_in_what_the_model_reads(tools, scope):
    """Returning chapter 1's text under the heading the model asked for would let it narrate
    "in chapter three..." over passages from chapter one — accurate content, invented provenance."""
    message = call(tools["look_up_chapter"], {"chapter": 3}, scope)

    assert "chapter 3 is beyond" in message.content
    assert "showing chapter 1" in message.content


def test_progress_is_reported_without_leaking_what_is_ahead(tools, scope):
    content = call(tools["get_listener_progress"], {}, scope).content
    assert "chapter 1" in content


# ------------------------------------------------------- the artifact channel


def test_the_model_reads_the_rendered_text_not_the_records(tools, scope):
    """`content_and_artifact` is what lets chunk records carry `position` for layer 4 without
    entering the prompt or the token budget."""
    message = call(tools["search_transcript"], {"query": "keeper"}, scope)

    assert isinstance(message.content, str)
    assert isinstance(message.artifact, list)
    assert "position" not in message.content
    assert all("position" in record for record in message.artifact)


def test_chunks_are_recoverable_from_the_message_history(tools, scope):
    """Read from the artifact rather than by re-parsing the rendered string: recovering `position`
    from formatted text would be a guess, and layer 4 needs it exactly."""
    message = call(tools["search_transcript"], {"query": "keeper"}, scope)
    history = [HumanMessage("q"), AIMessage("thinking"), message]

    recovered = chunks_from_messages(history)
    assert recovered == message.artifact


def test_messages_without_artifacts_are_ignored():
    assert chunks_from_messages([HumanMessage("q"), AIMessage("no tools used")]) == []


# ------------------------------------------------------- layer 4: the postcondition must fire


def test_the_postcondition_passes_on_permitted_tool_evidence(tools, scope, kessel_index):
    message = call(tools["search_transcript"], {"query": "keeper"}, scope)
    assert_within_permitted_region(
        kessel_index, chunks_from_messages([message]), until_chapter=1
    )


def test_the_postcondition_catches_a_tool_that_returns_an_out_of_range_position(kessel_index):
    """**The test that proves layer 4 exists rather than decorates.**

    A tool is made to return a position beyond the permitted region — the failure that would occur
    if layers 1 to 3 were all bypassed at once. Without `chunks_from_messages` the postcondition
    would be handed an empty list on this path and pass, which is precisely the silent hole the
    plan warns this layer has by default.
    """
    leaked = ToolMessage(
        content="rendered text the model saw",
        artifact=[{"position": len(kessel_index) - 1, "text": "the ending"}],
        tool_call_id="call-1",
    )
    recovered = chunks_from_messages([leaked])
    assert recovered, "the leak must be visible to the postcondition at all"

    with pytest.raises(SpoilerLeak, match="outside the permitted region"):
        assert_within_permitted_region(kessel_index, recovered, until_chapter=1)


def test_an_empty_history_does_not_silently_pass_for_the_wrong_reason(kessel_index):
    """`assert_within_permitted_region([])` is vacuously true. That is correct, and it is also why
    the test above asserts the records were recovered *before* asserting the raise — otherwise a
    broken recovery would look like a passing guard."""
    assert_within_permitted_region(kessel_index, [], until_chapter=1)


# ------------------------------------------------------- the loop is bounded


def wants_tool():
    return AIMessage(
        content="",
        tool_calls=[{"name": "search_transcript", "args": {"query": "x"}, "id": "1",
                     "type": "tool_call"}],
    )


def test_the_budget_is_checked_before_the_tool_calls():
    """The ordering `route_on_context` established: an exhausted loop must terminate by design,
    not by running out of something. Checked second, one more call escapes on every pass."""
    over_budget = [HumanMessage("q")] + [wants_tool()] * 9
    assert route_on_tool_budget(over_budget, max_tool_calls=4) == EXHAUSTED


def test_an_agent_with_budget_left_keeps_going():
    assert route_on_tool_budget([HumanMessage("q"), wants_tool()], max_tool_calls=4) == CONTINUE


def test_an_agent_that_stops_asking_is_done():
    assert route_on_tool_budget([HumanMessage("q"), AIMessage("answer")], max_tool_calls=4) == DONE


def test_the_budget_counts_calls_not_turns():
    """A single message can carry several tool calls, and each one costs a search."""
    many = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_transcript", "args": {"query": f"q{i}"}, "id": str(i),
             "type": "tool_call"}
            for i in range(5)
        ],
    )
    assert count_tool_calls([many]) == 5
    assert route_on_tool_budget([many], max_tool_calls=4) == EXHAUSTED


def test_the_budget_default_is_configured_not_hardcoded():
    from app.config import Settings

    assert Settings(_env_file=None).max_tool_calls > 0
    assert Settings(_env_file=None).enable_agentic_retrieval is False, "ships off until measured"
