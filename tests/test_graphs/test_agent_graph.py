"""The agent loop: does it terminate, and can it skip its guard?

`agent_tools.py`'s tests cover the four spoiler layers. These cover the two things a *loop* adds —
it can fail to stop, and it can find a path to END that bypasses the postcondition. Both are
failures of graph shape rather than of any node, so both are tested by traversal.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.graphs.agent_graph import build_agent_graph, scope_for
from app.services.faiss_service import SpoilerLeak
from tests.conftest import RecordingFakeChat


class ScriptedAgent(RecordingFakeChat):
    """Emits a fixed sequence of replies, so loop shape is decided by the test rather than luck.

    `bind_tools` is accepted and ignored: what the model *would* do with the schema is not what
    these tests are about, and honouring it would make the sequence depend on the model's whim.
    """

    replies: list = []
    bound_choices: list = []

    def bind_tools(self, tools, **kwargs):
        # The *sequence* matters, not the last value. Recording only the latest would make
        # "forcing is dropped after hop one" pass trivially, since the last hop never forces.
        self.bound_choices.append(kwargs.get("tool_choice"))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._record(messages)
        index = min(len(self.calls) - 1, len(self.replies) - 1)
        return ChatResult(generations=[ChatGeneration(message=self.replies[index])])


def wants(query="keeper", call_id="1"):
    return AIMessage(
        content="",
        tool_calls=[{"name": "search_transcript", "args": {"query": query}, "id": call_id,
                     "type": "tool_call"}],
    )


def answers(text="The keeper was Marianne. [ch1 0:12]"):
    return AIMessage(content=text)


@pytest.fixture
def run(kessel_index, embedder):
    def go(replies, max_tool_calls=4, until_chapter=1, force=True):
        model = ScriptedAgent(replies=replies, bound_choices=[])
        graph = build_agent_graph(
            model, lambda _cid: kessel_index, embedder,
            max_tool_calls=max_tool_calls, force_first_search=force,
        )
        return graph.invoke(
            {
                "messages": [HumanMessage("Who was the keeper?")],
                "content_id": "kessel-point",
                "until_chapter": until_chapter,
                "until_time_seconds": 0.0,
            },
            context=scope_for(kessel_index, embedder, until_chapter=until_chapter),
        )

    return go


# ------------------------------------------------------------------ it terminates


def test_a_normal_run_searches_then_answers(run):
    final = run([wants(), answers()])

    assert "Marianne" in final["answer"]
    assert final["tool_calls_used"] == 1
    assert not final.get("disclaimed")


def test_an_agent_that_never_stops_searching_is_stopped(run):
    """**The failure `tools_condition` cannot prevent.** It routes purely on whether the last
    message carries tool_calls, and recursion_limit is 10007 — so without a budget the only bound
    is wall clock and spend against a paid API."""
    final = run([wants(f"q{i}", str(i)) for i in range(50)], max_tool_calls=3)

    assert final["tool_calls_used"] <= 3, "the budget did not bind"
    assert final["disclaimed"] is True


def test_at_budget_it_degrades_rather_than_returning_bare(run):
    """An agent that ran out of searches has not finished, it has stopped. Routing to END would
    ship an answer that skipped the guards the requery loop degrades through."""
    final = run([wants(f"q{i}", str(i)) for i in range(50)], max_tool_calls=2)

    assert final["disclaimed"] is True
    assert final["answer"].endswith(
        "Treat the details as uncertain and check the cited passages."
    ), "the budget-exhausted path must use the same disclaimer as the requery give-up"


def test_the_budget_is_configurable_not_hardcoded(run):
    assert run([wants(str(i), str(i)) for i in range(50)], max_tool_calls=1)["tool_calls_used"] <= 1
    assert run([wants(str(i), str(i)) for i in range(50)], max_tool_calls=5)["tool_calls_used"] <= 5


# ------------------------------------------------------------------ the guard cannot be skipped


def test_every_terminal_path_goes_through_the_postcondition(kessel_index, embedder):
    """Graph shape, asserted by inspection rather than by hoping a test happened to take the path.

    Two ways an answer can reach the end — the model stopped asking, or the budget ran out — and
    both must pass the spoiler check. A third edge straight to END would be invisible in any
    behavioural test that did not happen to exhaust the budget.
    """
    model = ScriptedAgent(replies=[answers()], bound_choices=[])
    graph = build_agent_graph(model, lambda _cid: kessel_index, embedder)

    edges = graph.get_graph().edges
    into_end = {edge.source for edge in edges if edge.target == "__end__"}
    assert into_end == {"spoiler_postcondition"}, (
        f"something reaches END without the spoiler check: {into_end}"
    )


def test_a_leaked_tool_result_raises_at_the_terminal(kessel_index, embedder):
    """Layers 1-3 all bypassed at once. The postcondition is the only thing left, and it fires.

    A ToolMessage carrying a position outside the permitted region is injected into the history
    directly — which is what a compromised or buggy tool would produce.
    """
    leak = ToolMessage(
        content="rendered", artifact=[{"position": len(kessel_index) - 1}], tool_call_id="1"
    )
    model = ScriptedAgent(replies=[answers()], bound_choices=[])
    graph = build_agent_graph(model, lambda _cid: kessel_index, embedder)

    with pytest.raises(SpoilerLeak):
        graph.invoke(
            {
                "messages": [HumanMessage("q"), leak],
                "content_id": "kessel-point",
                "until_chapter": 1,
                "until_time_seconds": 0.0,
            },
            context=scope_for(kessel_index, embedder, until_chapter=1),
        )


# ------------------------------------------------------------------ the first hop is forced


def test_the_first_hop_is_forced_to_search(run, kessel_index, embedder):
    """The failure worth preventing is not a bad search, it is *no search* — an answer from
    parametric memory is fluent, uncited and about a recording the model half-remembers."""
    model = ScriptedAgent(replies=[wants(), answers()], bound_choices=[])
    graph = build_agent_graph(model, lambda _cid: kessel_index, embedder)
    graph.invoke(
        {"messages": [HumanMessage("q")], "content_id": "kessel-point",
         "until_chapter": 1, "until_time_seconds": 0.0},
        context=scope_for(kessel_index, embedder, until_chapter=1),
    )

    assert model.bound_choices[0] == "any", (
        f"the first hop must force a search; saw {model.bound_choices}"
    )


def test_forcing_is_dropped_after_the_first_hop(kessel_index, embedder):
    """Leaving it on would make the agent unable to ever stop searching — a livelock wearing a
    safety feature's clothes."""
    model = ScriptedAgent(replies=[wants(), answers()], bound_choices=[])
    graph = build_agent_graph(model, lambda _cid: kessel_index, embedder)
    graph.invoke(
        {"messages": [HumanMessage("q")], "content_id": "kessel-point",
         "until_chapter": 1, "until_time_seconds": 0.0},
        context=scope_for(kessel_index, embedder, until_chapter=1),
    )

    assert len(model.bound_choices) >= 2, "expected a second hop to inspect"
    assert model.bound_choices[1:] == [None] * (len(model.bound_choices) - 1), (
        f"forcing leaked past the first hop, which is a livelock: {model.bound_choices}"
    )


def test_forcing_can_be_switched_off(run, kessel_index, embedder):
    model = ScriptedAgent(replies=[answers()], bound_choices=[])
    graph = build_agent_graph(
        model, lambda _cid: kessel_index, embedder, force_first_search=False
    )
    final = graph.invoke(
        {"messages": [HumanMessage("q")], "content_id": "kessel-point",
         "until_chapter": 1, "until_time_seconds": 0.0},
        context=scope_for(kessel_index, embedder, until_chapter=1),
    )

    assert model.bound_choices == [None], "nothing should be forced when the flag is off"
    assert final["tool_calls_used"] == 0, "this is the no_tool_call_rate case, and it is allowed"


# ------------------------------------------------------------------ the cutoff never enters state


def test_the_tools_read_the_cutoff_from_context_not_state(run, kessel_index, embedder):
    """State is writable by a node and, in a messages-carrying graph, is indirectly influenced by
    model output. The security copy is the immutable one; state's copy is for reporting."""
    model = ScriptedAgent(replies=[wants(), answers()], bound_choices=[])
    graph = build_agent_graph(model, lambda _cid: kessel_index, embedder)

    # State claims no restriction; context says chapter 1. The tools must obey the context.
    final = graph.invoke(
        {"messages": [HumanMessage("q")], "content_id": "kessel-point",
         "until_chapter": 0, "until_time_seconds": 0.0},
        context=scope_for(kessel_index, embedder, until_chapter=1),
    )

    from app.graphs.agent_tools import chunks_from_messages

    for record in chunks_from_messages(final["messages"]):
        assert record["chapter_id"] <= 1, "a tool honoured state's wider bound over the context's"
