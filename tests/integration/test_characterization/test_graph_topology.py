"""The wiring, pinned structurally.

Nodes moved to other modules during this restructure and were re-registered. Every behavioural test
in this suite would still pass if `bump_retry` were dropped from the regenerate branch, because
the paths that reach it are conditional and most fixtures never take them. This file is the one
that fails.

Two views, deliberately:

* `compiled.get_graph()` is fully public — it is what `draw_mermaid` renders. It is also a
  *derived* view, with two rendering quirks worth knowing (see `topology`).
* `compiled.builder` is the declared StateGraph. It carries the router path maps verbatim, which
  the drawn view flattens. Slightly less public; used only for the branch assertion, where it is
  the only thing that expresses "GIVE_UP maps to no_content" as opposed to "there is an edge".

Neither test looks at a Pregel channel, a trigger, or anything under `_internal`.
"""

from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph

# Registration order, from app/graphs/query_graph.py:133-143. Order is not semantically
# load-bearing — LangGraph dispatches on triggers, not registration sequence — but it is a free
# diff-detector on the one block of code the restructure rewrote.
EXPECTED_NODES = [
    "analyse_query",
    "spoiler_filter",
    "faiss_search",
    "score_relevance",
    "requery",
    "context_assembly",
    "generate",
    "self_check",
    "bump_retry",
    "disclaim",
    "no_content",
]

# (source, target, branch label or None, is_conditional).
EXPECTED_EDGES = {
    (START, "analyse_query", None, False),
    ("analyse_query", "spoiler_filter", None, False),
    ("spoiler_filter", "faiss_search", None, False),
    ("faiss_search", "score_relevance", "found", True),
    ("faiss_search", "no_content", "empty", True),
    ("score_relevance", "context_assembly", "enough", True),
    ("score_relevance", "requery", "requery", True),
    ("score_relevance", "no_content", "give_up", True),
    ("requery", "faiss_search", None, False),
    ("context_assembly", "generate", None, False),
    ("generate", "self_check", None, False),
    ("self_check", END, "accept", True),
    ("self_check", "bump_retry", "regenerate", True),
    ("self_check", "disclaim", "disclaim", True),
    ("bump_retry", "generate", None, False),
    ("disclaim", END, None, False),
    ("no_content", END, None, False),
}

EXPECTED_BRANCHES = {
    "faiss_search": {"found": "score_relevance", "empty": "no_content"},
    "score_relevance": {"enough": "context_assembly", "requery": "requery", "give_up": "no_content"},
    "self_check": {"accept": END, "regenerate": "bump_retry", "disclaim": "disclaim"},
}


def topology(compiled) -> set[tuple[str, str, str | None, bool]]:
    """The drawn graph as a comparable set, with two version quirks normalised away.

    1. **Order.** `langgraph/pregel/_draw.py:66` accumulates edges into a `set` and emits
       `sorted(edges)`, then *appends* synthesised END edges for terminal nodes
       (`_draw.py:247-253`). So the list is neither insertion-ordered nor fully sorted. Compared
       as a set, none of that can matter.

    2. **Dropped labels.** `_draw.py:243` is `data=label if label != dest else None` — a
       cosmetic nicety for the mermaid renderer. It means `score_relevance -> requery` under the
       label "requery" arrives with `data=None`, and so does `self_check -> disclaim`. Two of
       eight branch labels would be invisible. Re-deriving `e.data or e.target` on conditional
       edges undoes it, so a label genuinely changing to something else still fails.

    Uses only Edge.source/.target/.data/.conditional, the four public fields of
    langchain_core.runnables.graph.Edge.
    """
    return {
        (edge.source, edge.target, (edge.data or edge.target) if edge.conditional else edge.data,
         edge.conditional)
        for edge in compiled.get_graph().edges
    }


def test_the_graph_compiles(stub_graph):
    """`build_query_graph` returns a compiled graph and does not raise.

    There is no module-level compiled graph to import, so "does it compile" is only answerable by
    calling the builder — which is also the assertion that the eleven `add_node` calls and the
    seventeen edges are mutually consistent, since `compile()` validates unreachable targets.

    The load-bearing part is the `stub_graph` fixture having been built at all without raising;
    `isinstance` names what that produced so this test is not tautologically true of anything
    with the right method names.
    """
    assert isinstance(stub_graph, CompiledStateGraph)
    assert hasattr(stub_graph, "invoke")
    assert hasattr(stub_graph, "stream")
    assert hasattr(stub_graph, "get_graph")


def test_building_the_graph_touches_neither_the_embedder_nor_the_index():
    """Why every other test in this file can use a stub, stated as an assertion.

    `count_tokens` closes over `embedder.tokenizer` without evaluating it, and the index provider
    is only called from inside a node body. If a later refactor moves either access to build
    time, this fails here rather than turning the cheap fixtures into a 90 MB model load nobody
    notices.
    """
    from app.graphs.query_graph import build_query_graph

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError(f"build_query_graph read embedder.{name} at build time")

    def forbidden_provider(book_id):
        raise AssertionError("build_query_graph resolved an index at build time")

    build_query_graph(Forbidden(), forbidden_provider)


def test_the_node_roster_is_exactly_these_eleven_in_this_order(stub_graph):
    drawn = [name for name in stub_graph.get_graph().nodes if not name.startswith("__")]
    assert drawn == EXPECTED_NODES


def test_start_and_end_are_the_only_synthetic_nodes(stub_graph):
    assert set(stub_graph.get_graph().nodes) == {START, END, *EXPECTED_NODES}


def test_the_edge_topology_is_exactly_this(stub_graph):
    """The wiring regression tripwire.

    Verified to fail: rewiring REGENERATE from "bump_retry" to "generate" — a one-word change
    that no behavioural test in the suite catches — drops
    ("self_check", "bump_retry", "regenerate", True) and ("bump_retry", "generate", None, False)
    and adds ("self_check", "generate", "regenerate", True).
    """
    assert topology(stub_graph) == EXPECTED_EDGES


def test_every_router_maps_every_label_to_the_same_target(stub_graph):
    """The path maps, which the drawn view flattens into unlabelled edges.

    Read off the declared StateGraph rather than the compiled Pregel: `Branch.ends` is the
    literal dict passed to `add_conditional_edges`, so this pins the mapping and not merely the
    existence of an edge.
    """
    ends = {
        source: dict(branch.ends)
        for source, branches in stub_graph.builder.branches.items()
        for branch in branches.values()
    }
    assert ends == EXPECTED_BRANCHES


def test_each_conditional_edge_is_routed_by_the_named_router(stub_graph):
    """Swapping route_on_context for route_on_answer would leave the edge set identical."""
    routers = {
        source: sorted(branches) for source, branches in stub_graph.builder.branches.items()
    }
    assert routers == {
        "faiss_search": ["route_on_retrieval"],
        "score_relevance": ["route_on_context"],
        "self_check": ["route_on_answer"],
    }


def test_only_three_nodes_branch(stub_graph):
    assert set(stub_graph.builder.branches) == {"faiss_search", "score_relevance", "self_check"}
