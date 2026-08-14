"""Local tool registry for the query graph's LLM calls.

Every other `__init__.py` in this app is zero bytes: imports here are all deep paths, and there
is nothing to re-export. This one is the deliberate exception. A tool registry needs exactly one
call site — "the place that assembles the list an LLM gets bound to" — and a package's
`__init__.py` is that site by convention, so the first tool this app grows has one obvious place
to be registered rather than a fresh decision about where.

There are no tools yet. No node under app/nodes binds tools to an LLM call, and nothing in this
repo imports `langchain_core.tools` or uses the `@tool` decorator — grepped for both, neither
exists today. `get_local_tools()` returns an empty sequence honestly rather than staging a
`@tool`-decorated example function, which would be dead code with no caller.

The return type is a plain `Sequence[object]`, not `Sequence[langchain_core.tools.BaseTool]`.
`langchain_core` is importable in this venv (it rides in as a langgraph dependency) but it is not
in requirements.txt and nothing in this app imports it — typing against it here would make this
placeholder the one place that quietly adds an undeclared dependency.
"""

from __future__ import annotations

from typing import Sequence


def get_local_tools() -> Sequence[object]:
    """The tools available to nodes that bind tools to an LLM call — currently none.

    Nothing calls this yet. It exists so that when the first tool is written, there is one
    obvious function to add it to and one obvious call site (wherever a node builds its LLM
    call) to wire it into, instead of inventing both at once.
    """
    return []
