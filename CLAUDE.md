# CLAUDE.md

Rules this restructure enforced, the commands to run things, and the traps found along the way.
For a tour of the codebase, read README.md — this file assumes you already have the layout.

## Layering rules

- **Graph files are wiring, plus two lines of dependency defaulting.** `app/graphs/query_graph.py`
  is 79 lines: imports, `add_node`/`add_edge`/`add_conditional_edges`/`compile`, and two lines that
  are not pure wiring — `llm = llm or NullLLM()`, and a `count_tokens` lambda that borrows the
  *embedding* model's own tokenizer as context assembly's token-budget estimate, a real tunable
  rather than plumbing. Routing policy is in `app/graphs/routing.py` (the three `route_on_*`
  functions and their label constants); the three terminal nodes (`bump_retry`, `disclaim`,
  `no_content`) are in `app/nodes/generation/terminal.py`.
- **Ingestion is unreachable from graph code, enforced by a test, not convention.**
  `tests/integration/test_contracts/test_import_boundaries.py` imports `app.graphs.query_graph` in
  a subprocess and pins its exact `app.*` closure (28 modules today); it fails if any `app.ingest.*`
  module, or a forbidden substring (`transcri`, `chunker`, `ingest`, ...), appears. `app/api/`
  legitimately imports both sides — it's the composition root, not part of either half.
- **Nodes are factories.** 8 of the 11 registered nodes are closures from `make_*(deps) -> node`
  functions; `bump_retry`/`disclaim`/`no_content` are plain functions with no dependencies. Call
  the factory with fakes to test a node — no graph needs to be built.
- `frontend/` has zero `from app.` imports. It's a separate deployable that talks to the API over
  HTTP, not a module that shares process state with it.

## Gotchas

1. **Prompt files must end in exactly one newline.** `app/prompts/loader.py` does
   `.rstrip("\n")`; the five `.md` files under `app/prompts/` are pinned by SHA-256 in
   `tests/integration/test_characterization/test_prompt_bytes.py` specifically because a loader
   using `.strip()` or nothing would silently change every prompt sent to OpenAI while every other
   test still passed. `query_analysis_system.md` contains a U+2014 em dash, so the loader's
   explicit `encoding="utf-8"` matters too — leave it off and this platform will still work, but
   don't assume that's universal. Not everything model-facing moved here: the `STYLE` dict and the
   "Corrections required…" clause in `app/nodes/generation/generate.py` are interpolated per-request
   rather than sent verbatim, so extracting them needs a templating layer, not a file read. Both are
   unpinned prose — a future edit to `STYLE` would invalidate the eval numbers in the README with
   nothing objecting. Prompts are also now a runtime file dependency: `SYSTEM_PROMPT = load_prompt(...)`
   runs at import time and reads from disk, so importing a node module can raise `FileNotFoundError`
   in a way that was impossible when the prompt was an inline string literal. Harmless today —
   `Dockerfile:24` is `COPY app/ app/`, so the `.md` files ship with the code — but the day this
   project gets a `pyproject.toml` and an installed wheel, these files need declaring as package data
   or they silently stop shipping.
2. **`import operator` must stay in `app/state/query_state.py`.** The module has
   `from __future__ import annotations`, so LangGraph resolves `Annotated[list[str], operator.add]`
   via `get_type_hints` against that module's own globals. Move the import to another module and
   both reducers (`errors`, `requery_history`) silently degrade to last-write-wins — nothing raises,
   `errors` just stops accumulating across nodes.
3. **`_token_sink` in `app/models/llm.py` is a module-level `ContextVar`.** If that file is ever
   reachable under two import paths, you get two ContextVars: `streaming_to()` writes one, the
   client reads the other, `/qa/ask/stream` emits zero token events, and the test suite still
   passes. One canonical import path, always — this is also why the repo has no shims.
4. **`PROJECT_ROOT` in `app/settings.py` is `Path(__file__).resolve().parent.parent`.** Move that
   file and `data/`, `faiss_store/`, and the SQLite DB path all resolve somewhere else, silently.
5. **`scripts/lib.sh` matches running processes with `pgrep -f <pattern>`**, where the pattern
   (`pattern_of`) is a separate string from the actual launch command (`command_of`). Change how a
   service is started without updating its pattern and `stop.sh`/`restart.sh` report "not running"
   while the process still holds the port.
6. **There's no pytest config and the package isn't installed.** `import app` works in tests only
   because `tests/__init__.py` → `tests/unit/__init__.py` / `tests/integration/__init__.py` → each
   subpackage's `__init__.py` is an unbroken chain, which is what makes pytest prepend the repo
   root to `sys.path`. A new test directory without `__init__.py` breaks collection for everything
   under it, not just the new directory — this bit the test suite once during the C18 split.
7. **`Services.index_for()` (`app/api/deps.py`) can rebuild an index inside a query request.**
   On a cache miss, if the on-disk FAISS index is missing or unreadable but SQLite still has the
   book's chunks, it calls `rebuild_index()` synchronously — re-embedding every chunk and rewriting
   the index file — before the request that triggered it can proceed. This is deliberate recovery
   logic, not a bug, but it means request latency isn't a reliable health signal: a reader whose
   index got deleted or never persisted will see one query silently balloon into a full re-embed
   with no indication in the response that anything unusual happened.
8. **`frontend/api.py` reads `VOXSEARCH_API_URL` / `VOXSEARCH_API_TIMEOUT` straight from the
   environment**, not from `Settings`. Deliberate: giving the frontend a `Settings` field would
   make the UI process import the backend package, which is exactly the coupling `frontend/`
   having zero `from app.` imports is meant to avoid.
9. **`docs/remove_ollama.md` keeps pre-restructure paths on purpose.** It's a record of a completed
   refactor as it was actually run (`app/services/llm_service.py`, `app/services/tracing.py`,
   `evaluation.sweep`, etc.). "Fixing" its paths to match the current tree would make it misreport
   history — it isn't live documentation and never claims to be.
10. **`TERMINAL = {COMPLETE, FAILED}` in `app/stores/jobs.py` is unreferenced.** Left in place
    pending a decision on where terminal-state checks should live; don't delete it as dead code
    without checking whether that decision has since been made.
11. **Four directories are empty husks left over from the restructure:** `app/services/`,
    `app/nodes/chunking/`, `app/nodes/embedding/`, and `app/nodes/transcription/` each hold nothing
    but a zero-byte `__init__.py`, and nothing imports any of them. They are not a service layer or
    a set of node packages waiting to be filled — everything that used to live there moved out by
    `git mv`: `app/services/faiss_service.py` → `app/retrievers/faiss_index.py`,
    `app/services/llm_service.py` → `app/models/llm.py`, `app/services/tracing.py` →
    `app/observability.py`, `app/nodes/chunking/chunk.py` → `app/ingest/chunker.py`,
    `app/nodes/chunking/chapter_detect.py` → `app/ingest/chapter_detect.py`,
    `app/nodes/embedding/embed.py` → `app/models/embeddings.py`, and
    `app/nodes/transcription/{transcribe,validate}.py` → `app/ingest/{transcribe,validate}.py`. The
    four now-empty directories were left behind rather than deleted, pending a decision on whether
    to remove them outright. Don't delete them without checking whether that decision has since
    been made, and don't infer a layer or a plan from their presence.

## Commands

Dev:
```bash
scripts/start.sh              # api + frontend; --all also starts mlflow; --status to check
scripts/stop.sh                # --force skips the ingestion-in-flight prompt
scripts/restart.sh
.venv/bin/python -m uvicorn app.main:app --port 8001                        # api, foreground
.venv/bin/python -m streamlit run frontend/app.py --server.port 8501        # frontend, foreground
```

Test:
```bash
.venv/bin/python -m pytest -q                # 492
.venv/bin/python -m pytest tests/unit -q         # 295 — no language model, no FastAPI TestClient
.venv/bin/python -m pytest tests/integration -q  # 197 — API, characterization, contracts, graphs
```

Eval:
```bash
.venv/bin/python -m evals.sweep --chunk-sizes 128,192,254 --failures
.venv/bin/python -m evals.sweep --chunk-sizes 64 --ablate-rerank      # needs a configured LLM
.venv/bin/python -m evals.sweep --chunk-sizes 64 --ablate-analysis    # needs a configured LLM
```

Ingest: there's no ingest CLI. A book goes in via the HTTP API — `POST /upload-audio` with all of
a book's audio files in one request (returns `202` with a `job_id`), then poll `GET /jobs/{job_id}`.
`POST /process-audio/{book_id}` re-runs ingestion on audio already uploaded.
