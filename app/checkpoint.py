"""Placeholder for the query graph's checkpointer — there isn't one yet.

`build_query_graph` (app/graphs/query_graph.py) ends with `graph.compile()`, no arguments: no
checkpointer, no store. There is no `thread_id` anywhere in this codebase and no `MemorySaver`,
`SqliteSaver` or `PostgresSaver` import to be found. Every request runs the graph start to finish
in one call and nothing survives it afterwards: state cannot be inspected between nodes once the
call returns, a dropped connection cannot resume where it left off, and there is no notion of a
conversation spanning requests — only a single stateless run per call.

This was never a deliberate decision against persistence; a checkpointer was simply never wired
in. Three modules already write as though one exists, which is why adding it later should be
mostly plumbing rather than a redesign:

- `app/nodes/retrieval/faiss_search.py` flattens FAISS hits to plain dicts before they enter
  state, because "LangGraph checkpointers serialise state, so dataclasses and numpy arrays would
  either fail to persist or bind the graph to in-process objects."
- `app/state/query_state.py` requires only `query`, `book_id`, `until_chapter` and
  `until_time_seconds`; every field filled in later is `NotRequired`, which "keeps a partially-run
  state a valid state — necessary for streaming and for resuming from a checkpoint."
- `app/graphs/query_graph.py` keeps the embedder, index provider and LLM in closures rather than
  in state "so state stays serialisable for checkpointing" — a checkpointer persists `QueryState`
  snapshots, not a graph's node closures.

What would go here once persistence is actually needed: a checkpointer instance (LangGraph ships
`MemorySaver` for in-process use, `SqliteSaver` or `PostgresSaver` for storage that survives a
process restart), passed into `build_query_graph`'s `graph.compile(checkpointer=...)` call, plus
a `thread_id` convention decided at the API layer so a session's runs can be told apart.

None of that is imported here. `langgraph_checkpoint_sqlite` is present in this venv but only as
a transitive pull, not a direct one — it is not in requirements.txt, and nothing in this app
imports it. This module is a placeholder, not the place an undeclared dependency arrives through.
"""

from __future__ import annotations
