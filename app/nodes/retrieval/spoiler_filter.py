from __future__ import annotations

from typing import Callable

from app.graphs.states import QueryState
from app.services.faiss_service import ContentIndex

IndexProvider = Callable[[str], ContentIndex]


def make_spoiler_filter(index_provider: IndexProvider):
    """Resolves how much of the recording the listener is allowed to see.

    The result is a single cutoff rather than a predicate: chunks are stored in
    (chapter_id, start_time) order, so both spoiler dimensions select a prefix and the
    stricter of the two wins. See app/services/faiss_service.py for the invariant.
    """

    def spoiler_filter(state: QueryState) -> dict:
        index = index_provider(state["content_id"])
        cutoff = index.permitted_cutoff(
            until_chapter=state.get("until_chapter", 0),
            until_time_seconds=state.get("until_time_seconds", 0.0),
        )
        update: dict = {"permitted_cutoff": cutoff, "total_chunks": len(index)}
        if cutoff == 0:
            update["errors"] = ["listener progress excludes the entire recording"]
        return update

    return spoiler_filter
