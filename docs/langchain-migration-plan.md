# VoxSearch → LangChain + LangGraph migration plan

> **For the agent executing this document.** This is a phased migration plan. Read "How to use this document" and "Non-negotiable constraints" in full before touching any code. Every factual claim marked **[V]** was empirically verified in this repo's venv on 2026-08-10; re-verify with the given command if anything behaves unexpectedly. Phases are ordered by dependency — do not reorder. Each phase has an explicit gate that must pass before the next begins.

---

## 1. Context: why this migration

VoxSearch is an audio RAG application: Faster-Whisper transcription → custom timestamp-aware chunker → FAISS `IndexFlatIP` → LangGraph query graph → Ollama/Llama generation, producing answers with `[chN M:SS]` citations back to the source audio. FastAPI + Streamlit + SQLite. Baseline: **349 tests collected, all passing in ~14s, no LLM or model download required.**

It works end to end but uses its frameworks at a fraction of their surface:

- **LangChain usage is zero.** `grep -rn "langchain" --include=*.py .` returns nothing. `langchain-core` 1.5.3 is in the venv only as a transitive dependency of `langgraph` and is never imported.
- **LangGraph is one import.** `app/graphs/query_graph.py:3` — `from langgraph.graph import END, START, StateGraph`. That is the entire surface in `app/`. `compile()` at `:168` takes no arguments: no checkpointer, no store, no cache. `langgraph-prebuilt` 1.1.0 (`create_react_agent`, `ToolNode`, `tools_condition`, `ToolRuntime`) is installed and entirely unused.

Three concrete defects follow from that, and fixing them is a large part of this plan's value:

1. **`app/api/routes.py:443`** rebuilds final graph state with `final.update(payload or {})` while consuming `stream_mode="updates"`. Because `errors` and `requery_history` are declared `Annotated[list[str], operator.add]` (`app/graphs/states.py:41,51`), the shallow merge makes them **last-writer-wins instead of accumulating**. `/qa/ask` and `/qa/ask/stream` therefore return different `warnings` for the same question. No test catches this — the equivalence test at `tests/test_api/test_routes.py:170` compares only 5 fields.
2. **`app/services/llm_service.py:208`** retries structured output in a `for attempt in (1, 2)` loop that re-sends the byte-identical `messages` built once at `:207`, at `llm_temperature = 0.0` (`app/config.py:94`). The resample is deterministic, so the retry cannot possibly succeed where the first attempt failed.
3. **`app/services/ingestion.py:181`** calls `future.result()`, which re-raises, so one failed file fails the entire job. A 12-file audiobook that fails on file 11 re-transcribes everything — about two hours at the measured 5.6x realtime. `learnings/04-langgraph.md` already identifies this gap: *"no way to resume a partially-completed run. That last one matters for a 40-minute ingestion job that dies at the embedding step."*

Additionally, `session_id` is threaded through `app/api/models.py:68`, `app/graphs/states.py:25` and `app/api/routes.py:365` and **read by no node** — there is no multi-turn conversation anywhere, server-side or client-side. Streamlit's history (`frontend/app.py:167`) is display-only and never transmitted (`frontend/api.py:80-90`).

### Organizing principle

**Adopt LangChain's interfaces, not its default implementations.**

Wrap the existing, measured logic in `Embeddings`, `BaseRetriever` and `BaseChatModel` so everything composes with LCEL, traces automatically in LangSmith, and works with LangGraph prebuilts — while the custom chunker, the `IDSelectorRange` spoiler filter and the deterministic self-check survive intact.

This has a practical consequence the executing agent must understand: **phases 1–5 change no graph node names.** The four graph-shape tripwire tests (§4) therefore pass untouched through those phases. If a tripwire goes red before Phase 6, you have changed graph shape by accident — **stop and revert; do not edit the test.**

### Decisions already taken by the project owner

| Decision | Choice | Implication |
|---|---|---|
| Provider | Provider-swappable behind config; default local and **tools-capable** (`llama3.1:8b`) | Cloud is a config change, not a rewrite. Local default preserves the README's no-cloud guarantee |
| Tool calling | **First-class production requirement** | Phase 7 is in scope, not optional. Ships behind a flag with measurement, but designed as a supported path |
| Multi-turn | LangGraph checkpointer + `thread_id` | Must be **durable** (SQLite now, Postgres-ready), not `InMemorySaver` |
| Ingestion | Transcript disk cache first, then the graph | Two independently shippable steps |
| Verification | Characterization goldens + spoiler-leak gate + the two free dataset fields | Phase 0 blocks everything else |

**Target outcome:** roughly −200 lines in `app/`, all three defects fixed, plus durable multi-turn conversation, tool-calling retrieval, and resumable ingestion.

---

## 2. How to use this document

1. **Work on a feature branch.** The repo convention (per project memory) is: always branch before working, never commit to `main`. Current branch at time of writing is `feat/langsmith-tracing`. Create a new branch off `main` for this work.
2. **Run the baseline first:** `.venv/bin/python -m pytest -q` must show 349 passing before you start. If it does not, stop and report.
3. **Do one phase per commit** (or per small commit series). Do not begin a phase until the previous phase's gate passes.
4. **Phase 0 is mandatory and blocking.** It builds the safety net that makes every later phase verifiable. Do not skip it, and do not interleave it with later phases.
5. **The venv has no `pip`** — it is uv-managed. `ls .venv/bin` shows only `python`, `python3`, `python3.12`. Install dependencies with `uv pip install` or the project's usual mechanism, and add the pin to `requirements.txt` with a comment explaining why, matching the existing house style (see the `langsmith` comment at `requirements.txt:5-6`).
6. **This is a learning-first project.** Every new concept gets a numbered note in `learnings/` (see §9). This is a deliverable, not optional polish.
7. **When a claim marked [V] matters to a decision you are about to make, re-verify it.** Framework behaviour changes between versions.

---

## 3. Verified environment facts

All verified in this repo's venv: `langgraph 1.2.10`, `langchain-core 1.5.3`, `langsmith 0.10.15`, `langgraph-prebuilt 1.1.0`, `langgraph-checkpoint 4.1.1`, `faiss-cpu 1.14.3`, `ollama 0.6.2`, `sentence-transformers 5.6.1`.

Several of these **invert the obvious approach**. Read them before designing anything.

| # | Verified fact | Consequence for this plan |
|---|---|---|
| V1 | `llama3:latest` reports `capabilities: ['completion']`. Verify: `curl -s localhost:11434/api/tags \| python -c "import json,sys; print([(m['name'],m.get('capabilities')) for m in json.load(sys.stdin)['models']])"` | **Ollama is not the blocker — Llama 3.0 is.** Tool calling arrived in Llama 3.1. `ollama pull llama3.1:8b` unlocks it with no provider change |
| V2 | `compile(checkpointer=...)` makes `thread_id` **mandatory**; bare `invoke(state)` raises `ValueError: Checkpointer requires one or more of the following 'configurable' keys` | `checkpointer` **must** default to `None` in `build_query_graph`, or ~20 tests and 4 conftest fixtures break instantly |
| V3 | With a checkpointer, a second `invoke` on the same `thread_id` makes `Annotated[list, operator.add]` keys **accumulate across turns** (`['x']` → `['x','x']`) | `errors` leaks turn 1's warnings into turn 5's `AskResponse.warnings`. Fix with `langgraph.types.Overwrite([])` |
| V4 | Unset `NotRequired` keys **persist** from the previous turn | Turn 2 would search turn 1's `search_query` before `faiss_search` runs. Also affects `retrieved_chunks`, `relevant_chunks`, `assembled_context`, `context_chunks`, `answer`, `self_check_results`, `check_feedback`, `permitted_cutoff` |
| V5 | Sync `graph.stream()` raises `TypeError: No synchronous function provided to "<node>"` on an async node | **Do not make nodes `async def`.** ~20 tests call sync `invoke`/`stream`. This is an unlisted 5th tripwire |
| V6 | `astream`/`ainvoke` run sync nodes in an executor and do **not** block the event loop | Native async streaming for **zero** node changes |
| V7 | ContextVars propagate into LangGraph's executor threads | Phase 1 can go async while keeping the existing ContextVar token sink, so the bug fix ships before the LLM migration |
| V8 | `stream_mode="messages"` streams **every** chat-model call, including `self_check`'s grounding audit | Must filter on `metadata["langgraph_node"] == "generate"`. The ContextVar sink got this for free because `structured()` never consulted it |
| V9 | `with_retry()` re-invokes the *identical* runnable; `with_fallbacks([other])` routes to a differently-configured instance | `with_retry` **reproduces** defect #2 exactly. Only `with_fallbacks` to a hotter instance fixes it |
| V10 | A global `set_llm_cache` **hit** delivers the whole message as one chunk instead of tokens | Silently breaks token streaming. Use per-instance `cache=` in `evaluation/` only, never the global |
| V11 | `GenericFakeChatModel.with_structured_output` and `FakeListChatModel.with_structured_output` both raise `NotImplementedError` (guard: `if type(self).bind_tools is BaseChatModel.bind_tools`) | The test double must be a **custom `BaseChatModel`**, not a LangChain fake |
| V12 | `langsmith.evaluate(target, data=[Example...], evaluators=[...], upload_results=False)` completes offline with `LANGSMITH_API_KEY` unset | LangSmith evaluators are adoptable **without** breaking the privacy default. Emits `LangSmithBetaWarning` |
| V13 | `evaluate_comparative` resolves experiments via `client.read_project` | Needs uploaded experiments. **Keep** `pair_by` / `format_ablation` for offline ablation |
| V14 | `Send` fan-out + checkpointer: on resume, `invoke(None, config)` re-ran **only** the failed branch and the not-yet-started ones. Verified on 8 branches with one deliberate failure | The resumability win is real and mechanically proven |
| V15 | `add_node(error_handler=...)` fires for a plain node but **not** for a `Send`-created task — the exception propagates and kills the run | Per-file failure isolation must be an in-node `try/except` |
| V16 | Only `langgraph.checkpoint.memory` and `langgraph.store.memory` are installed. `langgraph.checkpoint.sqlite`, `.postgres`, and `langgraph.store.sqlite` all raise `ModuleNotFoundError` | Durable checkpointing needs `langgraph-checkpoint-sqlite`, which pulls `aiosqlite` **and native `sqlite-vec`** — a second compiled artifact in the Docker build |
| V17 | `config={"max_concurrency": N}` caps the `Send` fan-out executor (via `get_executor_for_config`). Measured max 2 live threads at `N=2` | The measured 4-files-at-2-threads transcription finding is preservable |
| V18 | `DEFAULT_RECURSION_LIMIT = 10007`, not 25. Verify: `python -c "from langgraph._internal import _config; print(_config.DEFAULT_RECURSION_LIMIT)"` | The justification comment at `query_graph.py:45-47` is **stale**. The real reason for budget-first routing is unbounded wall clock (each requery = 1 LLM call + 1 search), not a superstep crash. Fix the comment; do **not** set `recursion_limit` |
| V19 | `stream(..., subgraphs=True)` yields `((namespace,), {node: update})` — different tuple arity. With `subgraphs=False`, inner node names vanish entirely | Subgraphs would break `routes.py:434` outright, or collapse the SSE stream from 7 stage events to 3. See §5 (declined) |
| V20 | `init_chat_model` is **not** in `langchain-core`; `langchain.chat_models` is `ModuleNotFoundError` | Provider switching needs the `langchain` package or a ~10-line local factory. Prefer the factory |
| V21 | `StateGraph.compile()` accepts `checkpointer`, `cache`, `store`, `interrupt_before`, `interrupt_after`, `debug`, `name`, `transformers` | All the machinery is available; none is used today |
| V22 | `langgraph.types` exposes `interrupt`, `Send`, `Command`; `langgraph.prebuilt` exposes `ToolNode`, `tools_condition`, `InjectedState`, `InjectedStore`, `ToolRuntime`, `ValidationNode`, `create_react_agent` | Confirmed importable. `create_react_agent` still imports without a warning in this venv, but its LangChain 1.x home is `langchain.agents.create_agent`, which needs the extra `langchain` package |
| V23 | The checkpoint serializer handles `np.ndarray` natively, but **`tuple` deserializes as `list`**, and frozen dataclasses emit `Deserializing unregistered type ... will be blocked in a future version` | Keep `Transcript`/`BookPart` out of checkpointed state and reconstruct at the fan-in |
| V24 | There is **no pytest config file** anywhere in the repo. `anyio` ships a `pytest11` plugin | Phase 0 must add one for markers (`requires_ollama`, `slow`) and an `anyio_backend` fixture. **Do not add `pytest-asyncio`** |

---

## 4. Non-negotiable constraints

### 4.1 Code that must not be replaced

**(a) `app/nodes/chunking/chunk.py` (365 lines) — the timestamp-aware chunker.**

`_concatenate` (`:267`) builds one flat string per chapter plus per-segment character spans. `_covering` (`:304`) bisects any character range back to the ASR segments it touches, which is where `Chunk.start_time` / `end_time` come from. `_silence_boundaries` (`:291`) hard-splits on ≥2s acoustic gaps. `_split_oversized` (`:162`) splits only between words because WordPiece is word-local — with a documented incident: a chunk budgeted at 254 tokens re-tokenised to 255 and failed an ingestion at chunk 148.

**Never replace this with `RecursiveCharacterTextSplitter` or any LangChain text splitter.** Concretely lost: citation markers (`context_assembly.py:17`), chronological context ordering (`:21`), audio seek references (`:66-67`), self-check citation matching (`self_check.py:79`), index duration stats (`faiss_service.py:93`), the spoiler filter's monotonicity precondition (`assert_retrieval_order`, `faiss_service.py:109`), and the **time-anchored evaluation ground truth** at `evaluation/dataset.py:38-50` (chunk relevance is judged by time overlap precisely because chunk ids change whenever chunk size changes, which is what the harness sweeps).

**(b) The spoiler filter mechanism.**

Chunks are stored in `(chapter_id, start_time)` order, so listener progress collapses to one integer via two `bisect_right` calls (`faiss_service.py:49-55`), applied with `faiss.IDSelectorRange(0, cutoff)` inside `SearchParameters(sel=...)` at `:71-78`. This is **exact and free** — filtering happens inside the flat scan, so `top_k` is filled from permitted candidates only.

`langchain_community.vectorstores.FAISS` post-filters on metadata, which silently returns **fewer than `top_k`** results whenever forbidden chunks outrank permitted ones. It also pickles by default, which this repo deliberately avoided (`save_index` uses `faiss.write_index` + hand-written JSON). **Keep `IndexFlatIP` + `IDSelectorRange`. Do not adopt LangChain's FAISS wrapper.**

**(c) The deterministic self-check (`app/nodes/generation/self_check.py`).**

Three of four checks are pure code: `check_citations_exist` (`:73`), `check_spoilers` (`:90`), `citation_coverage` (`:107`). Only grounding uses the model, and it is **extractive** — the model locates verbatim support, then the quote is verified against the context in code (`check_grounding`, `:150`), because measurement showed an 8B model asked for a verdict returns the agreeable one. **Do not replace with an LLM-as-judge.** These functions become the evaluators in Phase 9.

**(d) `evaluation/metrics.py`** — 79 lines with 16 tests whose expected values are worked out **by hand**, with a module docstring explaining why: a metric bug invalidates every conclusion and never announces itself. `random_hit_at_k` (`:62`) is analytic via `math.comb`, not sampled. **Do not migrate these to framework built-ins.** They are the asset.

### 4.2 The measurement culture

`enable_reranking = False` (`app/config.py:109`) and `enable_llm_query_analysis = False` (`:117`) are **measured decisions**, not oversights. Reranking moved hit@1 from 0.75 → 0.50 and MRR from 0.88 → 0.61 while adding 14.4s per query. LLM query classification lost to a 0.92-accurate regex.

Two rules follow:

1. **Every new LLM stage ships behind a config flag, default off, until `evaluation/sweep.py` justifies otherwise.**
2. Both findings were measured **on llama3 8B**. After the Phase 2 model change they must be **re-run**, because they may flip — a frontier or 3.1-class model may make reranking pay. Record the result either way; it is a finding worth having.

### 4.3 The graph-shape tripwire tests

Four tests in `tests/test_graphs/test_query_graph.py` assert graph structure:

| Location | Asserts | Fragility |
|---|---|---|
| `:72-81` | Node-set **subset** of 6 names | Adding nodes is safe; renaming/removing these 6 breaks it |
| `:170-181` | **Exact** happy-path visit order equality, 7 names including present-but-disabled `score_relevance` and `self_check` | Most brittle assertion in the suite. Any inserted/removed/renamed/reordered node fails it |
| `:254-261` | **Exact** terminal `no_content` branch order, 4 names | Same |
| `:184-204` | Back-edge traversal counts (`requery` × 2, `faiss_search` × 3) | Pins the `requery → faiss_search` cycle against `max_requeries = 2` |

**Guidance for the executing agent:** the `:170-181` exact-order test is not really a shape test — it is a *"no unannounced LLM stage has appeared"* test. Its brittleness is its function. **Do not weaken it to a subset check.** Only Phase 6 legitimately changes graph shape, and it needs exactly two one-line edits (prepending `contextualise_query` to the two exact-order lists) in the same commit as the node.

Also note V5: keeping nodes sync is a fifth, implicit tripwire.

---

## 5. Explicitly declined — do not do these

Flagged so a future agent does not "improve" the migration by adding them.

| Tempting | Why not |
|---|---|
| `langchain_community.vectorstores.FAISS` | Post-filters metadata → silently returns fewer than `top_k` when forbidden chunks outrank permitted ones, the exact failure `IDSelectorRange` avoids for free. Also pickles by default. **Strict regression on a headline correctness property** |
| `RecursiveCharacterTextSplitter` / any text splitter | Destroys the timestamp mapping. See §4.1(a) |
| `ContextualCompressionRetriever` / `LLMChainExtractor` | This **is** LLM reranking, already measured at hit@1 0.75 → 0.50, +14.4s/query. Do not re-import a measured regression under a different class name |
| Global `set_llm_cache()` | V10: a cache hit breaks token streaming. Production hit rate is ~zero anyway. Real value exists only in `evaluation/sweep.py` via per-instance `cache=` |
| **Subgraphs** for retrieval/generation | V19: breaks `routes.py:434` or collapses the SSE stream 7 events → 3, a user-visible regression, for **zero** new capability. The requery back-edge also crosses the proposed boundary awkwardly. Revisit only when a second consumer genuinely needs retrieval alone |
| `BaseStore` / long-term memory store | Nothing cross-thread to store. Listener progress belongs in `metadata_service.py` as a plain table readable by `/books`; routing it through a graph store to reach HTTP handlers is backwards. V16: no durable store backend installed anyway |
| Node-level `cache` in production | The default `key_func` pickles the whole node input (spoiler-safe but never hits). The tempting narrow `key_func` omitting `until_chapter`/`until_time_seconds` is a **silent spoiler leak** across requests, since one compiled graph is shared per process |
| `langchain-huggingface` / `HuggingFaceEmbeddings` | A `SentenceTransformer` wrapper you already have, and it would take ownership of the `.tokenizer` that the chunker and the context budget both borrow (`embed.py:45-49`, `query_graph.py:129`) |
| `langchain_core.output_parsers` JSON parsers | Strictly worse than Ollama's constrained decoding (`format=schema.model_json_schema()`). Parsing a maybe-JSON string is a downgrade from a grammar that cannot emit non-JSON |
| Converting nodes to `Runnable` classes | LangGraph accepts plain callables. `learnings/04-langgraph.md` names plain functions as a deliberate choice. Ceremony for zero capability |
| Making nodes `async def` | V5: breaks sync `stream()` and ~20 tests. V6: `astream` already gives you async without it |
| `pytest-asyncio` | V24: anyio's pytest plugin is already installed. One `anyio_backend` fixture suffices |
| `interrupt()` at the ingestion quality gate | The gate has never fired on real input (`README.md:557`), and there is no remediation to offer (`whisper_model` defaults to `base`, no larger model configured). Phase 8 uses a **better** interrupt: chapter-boundary confirmation |
| Wrapping `BookIndex` as a `VectorStore` | `VectorStore` pushes toward `add_texts`/`similarity_search` semantics that discard prefix filtering. `BaseRetriever` is the smaller, safer surface |

---

## 6. Phases

### Phase 0 — Safety net (blocking; no new dependencies)

**Goal:** make every later phase verifiable. Nothing else starts until this is committed and green.

**Steps:**

1. **Add a pytest config file** (V24) — `pytest.ini` or `[tool.pytest.ini_options]` in a new `pyproject.toml`. Register markers `requires_ollama` and `slow` (both deselected by default) and add an `anyio_backend` fixture returning `"asyncio"`.

2. **Write two RED tests for the known defects.** They must fail before the fix and pass after.
   - Extend `tests/test_api/test_routes.py:170` (`test_ask_stream_final_payload_matches_the_blocking_endpoint`) from 5 fields to include `warnings`, `requery_count`, `retry_count`. This pins defect #1. **It needs a query where ≥2 nodes write to `errors`** for last-writer-wins to be observable — e.g. a scripted LLM with no `RelevanceVerdicts` handler (so `relevance_score.py:144` appends) followed by the `disclaim` warning (`query_graph.py:98`).
   - A test firing two threads at the `Services.graph` property (`app/api/deps.py:81-85`, unguarded by a lock) asserting one identity.

3. **Introduce the `structured_or_none` seam** in `app/services/llm_service.py`, still backed by the existing `OllamaLLM`:
   ```
   structured_or_none(model, schema, messages) -> Schema | None
   ```
   **This is the single most important design move in the migration.** Every node's fail-open contract depends on `None` (`query_analysis.py:160`, `relevance_score.py:144`, `requery.py:56`, `self_check.py`), but `.with_structured_output()` **raises**. Putting the retry/None semantics in one function with one golden test means Phase 2 changes one place, not nine.
   Golden tests to pin: invalid JSON twice → exactly 2 client calls, returns `None`; invalid then valid → 2 calls, returns parsed; transport exception → exactly **1** call, returns `None` (no retry — current behaviour at `:238-240`); semantically-invalid-but-parseable → treated as `ValidationError`, retried.

4. **Add the `spoiler_postcondition` node** to `app/graphs/query_graph.py`, on the answering branches before `END`. Asserts every entry in `context_chunks` has `position < permitted_cutoff` and raises `SpoilerLeak` otherwise. `position` is already carried on every hit (`faiss_search.py:35`). O(k) on ~5 dicts. This guards the pipeline **today** and is the hard gate for Phase 7. Note this changes graph shape — update the two exact-order tripwires in the same commit.

5. **Create `tests/test_characterization/`** with goldens **inline in the test files** (no snapshot library — at this size inline diffs are what you want to read in review). Each file needs a docstring saying it pins incidentals deliberately. Cheapest seams first:
   - Full `AskResponse` dict for 3 fixed questions via `TestClient` (covers the whole pipeline plus `build_ask_response`, `routes.py:372`)
   - The **exact `final["assembled_context"]` string** — one assertion pinning chunker output, chronological order, dedup, `[chN M:SS]` header format and budget trimming. Highest-leverage golden in the repo
   - Stubbed-client request shape (extend `FakeClient`, `tests/test_services/test_llm_service.py:18`): that `format=<json schema>`, `temperature`, `num_ctx`, `keep_alive` and the system/user role split are unchanged
   - SSE event vocabulary and ordering (`sse_events()` helper already exists at `tests/test_api/test_routes.py:129`)
   - Full-run `errors` list **equality** — pins fail-open strings, their order, and the reducer together
   - Fail-open path per node: exact error strings from `query_analysis.py:159`, `relevance_score.py:144`, `requery.py:56`, `generate.py:60-72`, plus that `self_check` is skipped when `generated is False` (`self_check.py:189`) so no retry loop runs on a fallback answer

6. **Create `tests/test_safety/test_spoiler_leak.py`** — the highest-value single test in the plan, because the spoiler filter is the headline feature and the eval harness never exercises it (`evaluation/runner.py:114` calls `index.search` with no cutoffs).
   12 questions × a cutoff grid derived from **real chunk boundaries**: for each chapter `start - ε`, `start`, `start + ε`, chapter end; plus `until_chapter` 1/2/3; plus the 0/0 no-filter case. Invoke through the **compiled graph** with the recording fake. Assert per case:
   - every `retrieved_chunk` and `context_chunk`: `chapter_id <= until_chapter` and `start_time <= until_time_seconds`
   - `check_spoilers(answer, until_chapter, until_time_seconds) == []`
   - every `audio_reference` within the cutoff
   - when `cutoff == 0`: `retrieved_chunks == []`, `answer == NO_CONTENT_MESSAGE`, **and zero model calls**
   Plus the **adversarial half**: a fake whose completion always cites `[ch3 4:30]` regardless of cutoff. Assert `self_check` flags the breach, `route_on_answer` routes to `REGENERATE`, and after `max_answer_retries` the answer ships with `DISCLAIMER`. This proves the answer-side gate catches a *filter bug* rather than assuming the filter is correct.
   ~180 invocations against an exact index with a scripted model — seconds. If slow, keep 3 questions in CI and the full cross-product under `-m slow`.

7. **Pin these boundary behaviours** as characterization tests (they are current, intended behaviour — a "fix" during migration must be a conscious decision):
   - `until_time_seconds == chunk.start_time` exactly → chunk **included** (`bisect_right` semantics); `start_time - ε` → excluded
   - `until_chapter = 0` and `until_time_seconds = 0.0` → **no filter**, not no access (already at `test_query_graph.py:159`; promote it)
   - filtering is on `start_time`, so a chunk starting before the cutoff and **ending after it is returned**
   - `min(top_k, cutoff)` clamping and the `position < 0` skip (`faiss_service.py:74-84`)
   - `check_citations_exist` reports an invented marker **verbatim and unnormalised** (deliberate, `self_check.py:84-86`)

8. **Dataset additions (free, high value).** Add to `EvalQuestion` (`evaluation/dataset.py:23`), its loader (`:59`) and `validate_dataset` (`:74`):
   - **`progress_variants`**: `[{until_chapter, until_time_seconds, expect: "answerable" | "no_content"}]`, two per question (just before and just after the answer span). 12 questions → ~36 cases, and **the spoiler filter is measured for the first time.**
   - **`must_include`**: labelled key facts per question, e.g. `["nine", "twenty-three"]`, `["Marianne"]`, `["thirty-one"]`. Gives the project its **first answer-quality signal**. `expected_answer` is currently loaded (`:26`, `:64`) and read by nothing. Document in the docstring that this is key-fact recall, not faithfulness, and is gameable by verbosity — which is why `citation_coverage` is reported beside it.
   - Split `unanswerable` bookkeeping into `unanswerable_labelling` vs `no_content_expected`, or `validate_dataset`'s purpose quietly stops working once the graph is in the loop.

9. **Fix the stale comment** at `query_graph.py:45-47` and `tests/test_graphs/test_query_graph.py:58-61` (V18). The budget-first router design is still right, but the reason is unbounded wall clock, not a superstep crash.

**Gate:** both RED tests fail for the right reason; all characterization and spoiler-leak tests green on current `main` behaviour; `validate_dataset` clean with the new fields; 349 + new tests otherwise green.

---

### Phase 1 — Async streaming + defect #1 (no new dependencies)

**Goal:** fix the reducer bug and delete the hand-rolled concurrency. Highest value per unit of risk in the plan.

**File:** `app/api/routes.py:401-471`.

**Steps:**

1. `def ask_stream` → `async def ask_stream`; the body becomes a plain `async def body()` generator (`StreamingResponse` accepts it directly).
2. `services.graph.stream(state, stream_mode="updates")` → `services.graph.astream(state, stream_mode=["updates", "values"])`, which yields `(mode, payload)` tuples.
3. **The fix:** delete `final.update(payload or {})` (`:443`). Keep the **last `values` payload** as `final`. `values` mode emits fully-reduced state after each superstep, so `errors` and `requery_history` accumulate correctly and the two endpoints finally agree.
4. Delete the `threading` and `queue` imports, the `run()` closure, `threading.Thread(...).start()` (`:456`), `tracing.current_run_tree()` (`:427`) and `tracing.continued_from(parent_run)` (`:436`).
5. Delete `current_run_tree` (`tracing.py:217`) and `continued_from` (`:234`) — ~40 lines that exist **only** for the thread hop, as their own docstrings state.
6. **Keep `streaming_to()` this phase** (V7). ContextVars propagate into LangGraph's executor threads, so the sink still reaches the sync `generate` node. `stream_mode="messages"` does nothing yet (no chat model), so switching now would silently stop the token stream.
7. Leave `/qa/ask` sync — Starlette's threadpool is correct for a blocking CPU-bound pipeline, and the comment at `routes.py:333-337` explaining this stays valid.
8. Add a `threading.Lock` around the lazy compile at `deps.py:83`.
9. **Keep nodes sync** (V5).

**Gate:** 349 green plus both Phase 0 RED tests now pass; `/qa/ask` and `/qa/ask/stream` return identical `warnings` for a query where two nodes append; all Phase 0 goldens unchanged.

**Rollback:** single-file revert.

---

### Phase 2 — Provider-swappable chat model with tool calling

**Goal:** replace the hand-rolled Ollama client with a LangChain chat model, fix defect #2, delete ~300 lines, and make the provider a config choice.

**Dependencies to add:**
```
langchain-core==1.5.3      # promote transitive → explicit; your own stated rule at requirements.txt:5-6
langchain-ollama==1.1.0    # needs langchain-core>=1.2.21,<2 ✓ and ollama>=0.6.1,<1 ✓ (you pin 0.6.2)
langchain-openai           # optional, only if cloud is wanted
langchain-anthropic        # optional, only if cloud is wanted
```
`langchain-ollama` 1.1.0 resolves against existing pins with **zero resolver churn**. **Do not install the `langchain` meta-package** — its only draw is `create_agent`/`init_chat_model`, and a ~10-line factory is cheaper (V20).

**Steps:**

1. **Change the default model to a tools-capable one:** `llm_model: str = "llama3.1:8b"` in `app/config.py:92`. Run `ollama pull llama3.1:8b`. Verify capabilities include `tools` (V1).
2. **Re-run the two ablations on the new model and record the results:**
   ```
   python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank
   python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis
   ```
   Both `enable_reranking` and `enable_llm_query_analysis` were disabled on evidence from llama3 8B. They may flip. Whatever happens, write it down — this is a finding, not a chore.
3. **Add a provider factory** in `app/services/llm_service.py`: `llm_provider: str = "ollama"` in `Settings`, dispatching to `ChatOllama` / `ChatOpenAI` / `ChatAnthropic`. Local stays the default so the README's no-cloud guarantee holds; cloud becomes one setting. If cloud is enabled, mirror the `enable_tracing` discipline — a logged warning that transcript excerpts are leaving the machine.
4. **Build three model configurations** from that factory: `answer_model` (temperature 0.0), `audit_model` (0.0, used via structured output), `audit_resample` (temperature ≈0.3, the fallback).
5. **Replace `structured()` behind the Phase 0 seam** with `with_structured_output(schema, method="json_schema", include_raw=True)`.
   **Pass `method` explicitly.** The default may be tool-calling, which would silently move you off Ollama's native constrained decoding — a behaviour change disguised as a refactor. `method="json_schema"` is the same mechanism as the current `format=schema.model_json_schema()` (`:224`), so measured behaviour is preserved.
6. **Fix defect #2 with `with_fallbacks`, not `with_retry`** (V9):
   ```
   audit_model.with_structured_output(S, include_raw=True)
       .with_fallbacks([audit_resample.with_structured_output(S, include_raw=True)])
   ```
   Attempt 2 is now a genuinely different sample. Use `include_raw=True` for parse/validation failure and a trailing `.with_fallbacks([RunnableLambda(lambda _: None)])` for transport failure; `structured_or_none` returns `parsed or None`. ~15 lines replacing 38.
7. **`NullLLM` → `UnavailableChatModel(BaseChatModel)`** (~25 lines): `_generate` returns `AIMessage(content="")`; override `with_structured_output` to return `RunnableLambda(lambda _: None)`. This keeps `generate.py:66-72` and `query_analysis.py:160` **completely untouched**, so ~14 degraded-path tests stay green with no edits. **Do not** use `ChatOllama(validate_model_on_init=True)` — it raises at construction and would kill boot when Ollama is down; the current design degrades instead.
8. **Keep** `parse_keep_alive` (`:30` — the `time: missing unit in duration "-1"` incident), `available(refresh=False)` with its TTL cache (`/health` is polled ~1/s; an unreachable-but-not-refused Ollama otherwise blocks for the full timeout), `warm()` (`:125`, the ~10s 8B reload), and `get_llm()` (`:268`).
9. **Delete from `app/services/tracing.py`:** `LLMCall` (`:128-161`), `llm_span` (`:188`), `_usage` (`:164`), `_timings` (`:177`) — ~105 lines that exist only because the client is not a Runnable. langchain-core traces `BaseChatModel` calls as `run_type="llm"` natively with `usage_metadata` populated.
   **Verify first** that Ollama's ns durations (`prompt_eval_duration`, `eval_duration`) survive into `response_metadata`. If they do not, keep `_timings` as a ~25-line `BaseCallbackHandler.on_llm_end` — the prefill/decode split is what tells you where a slow answer went. Do not revive the span machinery around it.
10. **Keep in `tracing.py`:** `configure()` (`:32`), `is_enabled()` (`:75`), `flush()` (`:87`, still needed for langsmith-sdk#457), `span()` (`:104`, still wrapping the 5 ingestion stages). The env-var popping at `:29,41-43,56-58` matters **more** after migration, not less: LangChain builds run trees on every invoke, so a stray `LANGSMITH_TRACING` now leaks every node and every prompt rather than a handful of explicit spans.
11. **Migrate the test double.** `ScriptedLLM` (`tests/conftest.py:69`) → `RecordingFakeChat(BaseChatModel)` (V11 — LangChain fakes cannot do structured output):
    - `_generate` → `ChatResult`, recording rendered messages
    - `_stream` → **must** yield `ChatGenerationChunk(message=AIMessageChunk(...))`; an `AIMessage` fails pydantic validation. Call `run_manager.on_llm_new_token`
    - override `with_structured_output`, keeping `schema.__name__` dispatch so one instance serves all four schemas in one graph run
    - expose back-compat `prompts` / `systems` properties derived from recorded calls, so ~30 existing assertions keep passing. Retire them in a later, separate commit
    - **keep `label_every_excerpt` (`:111`)** regex-scraping the rendered human message. Its sensitivity to prompt format is a *feature* — it is the only thing that will notice if templating renumbers the excerpt list
12. **Strengthen `never_trace_the_test_suite`** (`tests/conftest.py:15`): also pop `LANGSMITH_API_KEY` and assert `langsmith.utils.tracing_is_enabled() is False`. Add a test that a full graph invoke with `enable_tracing=False` constructs no `langsmith.Client` (monkeypatch it to raise).
13. **Add one opt-in contract test** `@pytest.mark.requires_ollama`, deselected by default: a structured call returns an instance, and a deliberately unsatisfiable schema returns `None` rather than raising. This is the honest answer to fake drift.

**Rewrite:** `tests/test_services/test_llm_service.py` (7 tests against `OllamaLLM` internals die with the class) → ~5 tests on the surviving surface. In `tests/test_services/test_tracing.py`, the ~10 covering `configure`/`is_enabled`/`flush` survive; those importing `OllamaLLM`/`streaming_to` need repointing.

**Gate:** all Phase 0 goldens **byte-identical**; stubbed request shape still carries `format=<json schema>` with the same `temperature`/`num_ctx`/`keep_alive`; `structured_or_none` retry tests unchanged; **retrieval metrics exactly equal** — at default settings retrieval never touches the LLM, so any delta is a bug, which makes this the strongest and cheapest gate available; the opt-in real-model test passes.

**Rollback:** `get_llm()` is the single seam. Keep `OllamaLLM` on a branch for one release.

---

### Phase 3 — Native token streaming

**Goal:** delete the ContextVar sink; make streaming a graph property.

Ship **together with Phase 2** — otherwise the sink and `messages` mode coexist and the SSE contract is ambiguous.

**Steps:**

1. `astream(stream_mode=["updates", "messages", "values"])`.
2. **Filter on `metadata["langgraph_node"] == "generate"`** (V8). Without this, `self_check`'s grounding audit streams its JSON to the browser as if it were the answer. Belt-and-braces: also `.with_config(tags=["answer"])` on `answer_model` and check tags.
3. **Synthesize the `start` marker** from `(langgraph_node, langgraph_step)` changing. `langgraph_step` increments on the `bump_retry → generate` loop, so this is deterministic — no heuristics. This preserves the behaviour that a regenerated answer *replaces* rather than appends, which `frontend/app.py:218-219` depends on and `test_routes.py` asserts.
4. **Use `chunk.text`, never `chunk.content`** — `.text` is a `TextAccessor` handling both `str` and content-block lists, and `output_version` defaults from an env var, so content shape is not under your control.
5. Filter the trailing empty-content chunk.
6. Delete `_token_sink` (`llm_service.py:27`), `streaming_to` (`:43`), and the fake's sink code (`conftest.py:90-98`).

**Gate:** SSE goldens green plus four new pins — (a) no token event carries text from a non-`generate` model call, (b) exactly one `start` per generate attempt on a forced regeneration, (c) no empty token events, (d) the error path emits `error` then terminates. **Plus:** two simultaneous streams do not interleave tokens. The old thread+ContextVar design was thread-safe by construction; the new one must be request-safe by design. First-token latency not worse.

---

### Phase 4 — `Embeddings` + `BaseRetriever` wrappers

**Goal:** make retrieval composable and traceable while keeping `IndexFlatIP` + `IDSelectorRange`. This is also the foundation for Phase 7's tools.

**New file:** `app/services/langchain_adapters.py`.

**Steps:**

1. **`VoxEmbeddings(Embeddings)`** (~25 lines) delegating to `Embedder.encode`: `embed_documents(texts)` → `.tolist()`, `embed_query(text)` → `[0].tolist()`.
   `Embedder` **stays** the implementation — `.tokenizer` (`embed.py:45-49`, borrowed by both the chunker and `count_tokens` at `query_graph.py:129`), `.dimension`, `.max_input_tokens` and `assert_within_input_limit()` (the 254→255 guard) have no `Embeddings` equivalent. And `Embeddings` returns `list[list[float]]`, forcing a numpy round-trip, so **`ingestion.py:94` keeps calling `encode_chunks()` directly.** The wrapper exists for the retriever/query side only.
   *Honest note: this buys nothing functional on its own. Do it because the retriever needs it.*
2. **`BookRetriever(BaseRetriever)`** (~45 lines). `_get_relevant_documents(query, *, run_manager, until_chapter=0, until_time_seconds=0.0)` calls `BookIndex.search` **unchanged**, then maps `SearchHit → Document(page_content=chunk.text, metadata={chapter_id, start_time, end_time, chunk_index, token_count, score, position})`.
   **How the cutoff arrives:** declared per-call kwargs. Verified to work because declaring the params sets `_expects_other_args` in `__init_subclass__` — **but they are silently dropped when the retriever is embedded in a chain.** That is acceptable here because the call site (`faiss_search`) is direct, and it keeps `BookIndex.search`'s signature the single source of truth. Add a comment noting core's own "V1 retriever broke the interface" caveat and the removal risk. Documented fallback if that ever bites: `configurable_fields()`, which survives chains by reading `config["configurable"]`.
   **Book identity** comes from a `Services.retriever_for(book_id)` factory mirroring `index_for`'s LRU (`deps.py:87-115`). Book per retriever, progress per call.
3. Rewrite the `faiss_search` node body to `retriever.invoke(search_query, until_chapter=..., until_time_seconds=...)` plus a `doc_to_dict` mirroring the existing `hit_to_dict` (`faiss_search.py:35`). **State keeps plain dicts** — the checkpoint-serialisability rule at `faiss_search.py:14-18` survives verbatim.

**Gate:** **bit-identical vectors** (`np.array_equal` old vs new over the 41-segment fixture); FAISS scores equal to 1e-6; identical `(position, score)` lists for all 12 questions × the full spoiler grid; `IDSelectorRange` still present at `faiss_service.py:73`; spoiler-leak grid green. Watch for a wrapper adding `normalize_embeddings` or a query-instruction prefix, and for distance-vs-similarity sign conventions — `IndexFlatIP` scores are unnormalised inner products. **No acceptable delta:** a change here invalidates every index on disk.

---

### Phase 5 — Prompts as `ChatPromptTemplate`

**Goal:** prompts become inspectable, partial-able objects rendered as their own LangSmith runs.

**Four sites:** `generate.py:29` (`build_prompt`), `self_check.py:19` (`SYSTEM_PROMPT` + body), `relevance_score.py:78` (`build_prompt`), `query_analysis.py` (`LLM_SYSTEM_PROMPT`).

**Steps:**

1. **Keep the module-level `SYSTEM_PROMPT` constants as the template source** — `ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ...])`. Tests assert on them directly (`assert scripted_llm.systems[0] == SYSTEM_PROMPT`), and the rendered string must stay byte-identical.
2. `build_prompt` (`generate.py:29-46`) is conditional (the corrections block appends only on retry). Use `MessagesPlaceholder("corrections", optional=True)`, or two templates with a selector.
3. Use `.partial()` for the `STYLE` dict (`generate.py:16-21`).
4. **Audit every prompt for literal `{` / `}`.** `ChatPromptTemplate` treats them as variables where f-strings did not. Always pass interpolated values as template variables, never string-concatenate into the template.

**Gate:** **rendered prompts byte-identical** to the current f-strings for fixed states — 4 prompts × {with, without} retry feedback × 2 query styles. Cheapest gate in the plan and it fully de-risks the change: if a template renders differently, model behaviour changes and every measured number is void.

---

### Phase 6 — Durable checkpointer + real multi-turn

**Goal:** the plan's headline new capability. Highest risk; every specific hazard below has a named test.

**Dependencies:**
```
langgraph-checkpoint-sqlite   # needs langgraph-checkpoint>=4.1.0,<5 ✓ (you have 4.1.1)
                              # pulls aiosqlite AND native sqlite-vec — flag in the Dockerfile review
langgraph-checkpoint-postgres # the production path when you get there
```
Use `AsyncSqliteSaver` (the endpoint is async after Phase 1). **`MemorySaver` is not acceptable** — it dies with uvicorn and is not shared with the separate Streamlit process, and process death is a *documented* failure mode (`job_service.py:135` `fail_orphaned`).

**Steps:**

1. **`build_query_graph(..., checkpointer=None)`** → `compile(checkpointer=checkpointer)`. **The `None` default is load-bearing** (V2): `conftest.py`'s `query_graph`, `answering_graph`, `late_start_graph` fixtures and ~20 tests call `graph.invoke(new_query_state(...))` bare and must keep working. Only `deps.py:84` passes a saver; only `routes.py` passes `configurable.thread_id`.
2. **A separate database:** add `checkpoint_path: Path = PROJECT_ROOT / "data" / "conversations.db"` to `Settings`. **Not `settings.database_path`** — `MetadataStore.connect()` (`metadata_service.py:72-86`) opens short-lived connections with `timeout=30.0` and **no WAL**, so a long-lived checkpointer write transaction would make ingestion writes block 30s and then fail. Different lifecycle (prunable), different access pattern, no forced WAL migration on the source-of-truth DB.
3. **`thread_id = f"{book_id}:{session_id}"`** — namespace by book, because a conversation is scoped to a book and the same session asking about a second book must not inherit the first book's history. `session_id` already exists at `models.py:68`, `states.py:25` and `routes.py:365`.
4. **One new state key** in `app/graphs/states.py`: `messages: Annotated[list[AnyMessage], add_messages]`. It does **not** replace `query`/`answer` — those are this-turn scalars read by ~300 tests and both API models, while `messages` is append-only history. Wire in 3 lines: append `HumanMessage(query)` at turn start, `AIMessage(answer)` on accept / in `disclaim` / in `no_content`. **Cap it** with `trim_messages` or last-N-turns or checkpointed state grows without bound.
5. **Turn-scope discipline — the subtlest part of this plan** (V3, V4). In `states.py`:
   - `TURN_SCOPED: tuple[str, ...]` and `CONVERSATION_SCOPED: tuple[str, ...]`
   - `new_turn_state()` explicitly resets every turn-scoped key, wrapping the two reducer keys (`errors`, `requery_history`) in `langgraph.types.Overwrite([])`
   - **A test asserting `set(get_type_hints(QueryState)) == set(TURN_SCOPED) | set(CONVERSATION_SCOPED)`**, so a newly added state key *cannot* be added without classifying it. Same discipline as `assert_retrieval_order` (`faiss_service.py:109`) and the behavioural reducer test at `test_query_graph.py:22` — make the invariant fail loudly at test time rather than silently at runtime
   - A test running two turns on one `thread_id` asserting turn 2's `warnings` do not contain turn 1's
6. **`contextualise_query` node** between `START` and `analyse_query`, resolving "what happened to him?":
   - **Deterministic pre-filter first.** Only call the model when history is non-empty *and* the query looks anaphoric (standalone/leading pronouns with no proper noun present, or query < 5 tokens). Rewriting a query that needs no rewriting is how you break a working retrieval path — and `query_analysis.py:88` already establishes that regexes earn their place here
   - **Structured rewrite with `reason` declared first**: `StandaloneQuery(reason: str, standalone_query: str, referents: list[str])`. Constrained decoding emits fields in declaration order, so reasoning precedes the answer rather than rationalising it — the documented trick at `query_analysis.py:150-152`
   - **Writes `search_query`, never `query`.** Identical invariant to `requery.py:29-33`: `generate` must answer the question actually asked. `test_requery_searches_the_rewrite_but_answers_the_original_question` is the template for the new test
   - **Verify the rewrite in code, extractively.** Reject it (fall back to the original) if it introduces a proper noun appearing in neither the history nor the original query. ~10 lines, deterministic, same falsifiability pattern as `verify()` (`relevance_score.py:68`) and `check_grounding`'s verbatim-quote check. Without it, the model will invent a character name into the search query and you get confident, well-cited, wrong retrieval
   - Feed it **only the last N=2 turns** as (question, answer-first-sentence) pairs. Not the transcript, not the retrieved chunks
7. **Spoiler guard on history — a new attack surface on the headline feature.** A listener asks at chapter 9, rewinds, asks at chapter 3. Chapter-9 content now sits in `messages` and can leak back through the rewritten query or the prompt. `check_spoilers` validates *citations*, not *queries*. Two required guards, with their own test (model it on `test_spoiler_filter_flows_through_the_graph`):
   - store `until_chapter`/`until_time_seconds` **per turn** and **drop history turns whose progress exceeds the current request's**
   - draw the referent whitelist in step 6 only from permitted history
8. **Flag it:** `enable_query_contextualisation: bool = False` until measured. Add multi-turn question pairs to the eval dataset so it ships exactly as reranking did.
9. **Tripwire edits:** prepend `contextualise_query` to the two exact-order lists (`test_query_graph.py:170-181` and `:254-261`) **in the same commit as the node**. Node-set (subset) and back-edge-count tests need no change. Make the node **always present but disabled by default**, matching the existing `score_relevance`/`self_check` pattern; add an assertion that with the flag off it is a pass-through and `search_query == query` on turn 1, so the default configuration's cost stays pinned.
10. **README:** checkpoints persist questions and answers containing transcript excerpts to local disk indefinitely. This deserves the same treatment as the existing tracing paragraph, plus a retention/prune story and a default-off flag.

**Gate:** single-turn behaviour identical with no `thread_id`; turn 2's `warnings` do not contain turn 1's; a turn-2 cutoff is applied to turn 2 (a listener who rewinds is not served turn-1 context); spoiler-leak grid re-run with a `thread_id` present; message growth bounded.

---

### Phase 7 — Tool-calling retrieval

**Goal:** the production requirement — model-driven retrieval, with the spoiler guarantee provably intact.

Use **`ToolNode` + `tools_condition`** driven by the Phase 2 chat model. **Not `create_react_agent`** — its LangChain 1.x home is `langchain.agents.create_agent`, needing the extra `langchain` dependency, and a second chat-model instance risks diverging from the Phase 2 factory's tracing/streaming configuration.

```
START → agent ⇄ tools → ... → spoiler_postcondition → END
```

Tools: `search_transcript(query, top_k)`, `look_up_chapter(n)`, `get_listener_progress()`.

**The spoiler cutoff must be unbypassable. Four layers, all required:**

1. **Never a tool argument.** No tool signature mentions the cutoff, so it can never appear in model-generated JSON. Use `ToolRuntime` (V22): a parameter typed `runtime: ToolRuntime` is stripped from the schema shown to the model.
2. **In `runtime.context`, not state.** `StateGraph(QueryState, context_schema=ListenerScope)` with a **frozen** dataclass, passed as `invoke(state, context=ListenerScope(...))`. Context is run-scoped and immutable; state is writable by any node and, in a messages-carrying agent, indirectly influenced by model output. `InjectedState` would put the security boundary in a mutable channel. `InjectedStore` is wrong — the cutoff is per-request, not persisted.
3. **Enforcement stays in `BookIndex.search`**, which computes `permitted_cutoff` **itself** from raw bounds (`faiss_service.py:57-83`). **Never add an overload accepting a caller-supplied cutoff.** Note the existing pipeline already has this property: `faiss_search` passes the raw bounds through (`faiss_search.py:24-30`) and does *not* use the `permitted_cutoff` that `spoiler_filter` wrote — that value is informational. Preserve that. `look_up_chapter` must clamp to `min(n, scope.until_chapter or n)` **and return the clamped value in the tool result**, so the model cannot narrate a chapter it was not given.
4. **`spoiler_postcondition` from Phase 0** as the terminal assertion. It raises rather than returning a leaked answer.

**Measurement, following the established pattern:**

- `enable_agentic_retrieval: bool = False` in `Settings`, commented in house style
- `EvalConfig.retrieval_mode: Literal["fixed", "agent"] = "fixed"`, joining `label()` and `pair_by`'s key tuple (`sweep.py:196-206`)
- `--ablate-agentic` → `axes["retrieval_mode"] = ["fixed", "agent"]`
- `evaluate_question` takes a `retriever(question, index, scope)`. For `"agent"`, define the ranking as **the union of chunks its `search_transcript` calls returned, in first-seen order, deduped by `chunk_index`** — so hit@k / MRR / nDCG are computed on comparable objects
- **Report `mean_chunks_seen` beside every score.** An agent making 3 calls sees more chunks, so recall@10 flatters it. Same discipline as reporting `random_hit_at_k` beside `hit@k`
- New agent-only metrics: `tool_call_validity_rate`, `mean_tool_calls`, and **`no_tool_call_rate`** — a model answering from parametric memory instead of searching produces a fluent, uncited, ungrounded answer about a book it half-remembers, which is exactly what `no_content` and the citation system exist to prevent. **This number should decide whether the agent ships default-on.**

**Gate:** the spoiler-leak grid must pass **through the agent path**; `citation_validity == 1.00`; `no_tool_call_rate` recorded; a cost gate on model calls and tokens per query; the §4.3 back-edge budget invariant holds. Default stays off until the ablation justifies otherwise.

---

### Phase 8 — Ingestion: transcript cache, then graph

#### Step 1 — Transcript disk cache (no graph, no dependency, ~40 lines)

**This delivers the entire user-visible resumability win at a fraction of the risk. Ship it as its own change.**

Inside `_transcribe_all` (`app/services/ingestion.py:140-204`), persist each file's transcript as it completes:

```
data/transcripts/{book_id}/{filename}.{transcript_model}.json
```

Key on `(filename, size, mtime, transcript_model)`. `transcript_model` (`transcribe.py:104-113`) already encodes the decoding mode — `faster-whisper-base-batched8` vs `faster-whisper-base` — so a `fast=true` re-run **correctly misses** the cache, which matters because the repo is explicit that a book ingested one way is not interchangeable with the other. Size + mtime catch a re-uploaded file.

This survives process restart (which `InMemorySaver` does not) and makes `/process-audio/{book_id}` (`routes.py:179`) do what its docstring claims — re-chunk and re-embed without re-transcribing — instead of silently re-transcribing for two hours.

#### Step 2 — The ingestion graph

**New file:** `app/graphs/ingestion_graph.py`, following `build_query_graph`'s closure-injection pattern exactly.

```
START
 └─> plan_ingestion                 # detect_chapters, resolve paths, seed per-file work items
      └─(Send × N)─> transcribe_file # one per audio file; in-node try/except
           └─> collect_transcripts   # defer=True fan-in
                ├─(any failed)──> halt_for_resume ──> END
                └─(all present)─> assess_quality ─> assemble_book ─> chunk
                                   ─> embed ─> build_and_save_index ─> upsert_metadata ─> END
```

**Be honest in the new docstring about why this is a graph.** The routing is thin — one conditional edge, no loops. The justification is **resumability and per-stage testability**, not routing. Say so explicitly, or someone will delete it in six months citing the old docstring at `ingestion.py:53-56` ("A graph earns its ceremony through conditional routing and loops"), which was right on its own terms.

Also worth noting: `app/services/ingestion.py` has **no dedicated test file** today — its only coverage is 3 tests smuggled into `tests/test_nodes/test_transcription.py` (`:290`, `:342`, `:373`). The query graph has 30 tests because its nodes are independently callable closures. This rewrite gives the least-tested module in the app the same property.

**Required design points:**

- **`config={"max_concurrency": settings.whisper_parallel_files}`** (V17). Without it a 12-file book launches 12 concurrent decodes on the default `min(32, cpu+4)` pool, destroying the measured finding at `config.py:100-112` (four files at two threads was 1.44x faster; two files at four threads was *slower than sequential*). **Add a test asserting the cap is passed** — losing it is a silent 1.44x regression plus CPU thrash on a machine also answering questions. `whisper_num_workers` must keep matching (`config.py:112-114`) or CTranslate2 serialises the calls.
- **Per-file isolation is an in-node `try/except`** (V15), appending to a `failed_files` reducer channel.
- **Any failure → `halt_for_resume`; index nothing.** A partial book is a **spoiler bug**, and this is subtle enough to spell out: `assemble_book` (`chapter_detect.py:60-72`) offsets each part by the cumulative duration of the parts *it was given*. Drop chapter 11 and chapter 12's book-absolute times shift ~1 hour **earlier**. `assert_retrieval_order` still passes (both keys still increase), so **nothing raises** — and a listener genuinely at 10:00:00 gets a cutoff computed against a compressed timeline, which **over-includes** and surfaces content they have not heard. There is no duration probe anywhere in the repo (no ffprobe/ffmpeg/mutagen/soundfile/librosa) to repair the offset; duration comes only from a completed decode. **The user-visible feature is a Resume button, not a partial book.** (If partial success is ever wanted, the only safe case is a *trailing run* of failed files, since dropping a suffix shifts nothing. Gate on `failed_chapter_ids == the last k chapter ids`. Write it down; do not build it now.)
- **Keep transcripts and vectors out of state** — carry paths (V23). Checkpoints stay small, and the transcript cache and the checkpointer become the same substrate. Reconstruct `Transcript`/`BookPart` at the fan-in.
- **The fan-in asserts completeness, not just order.** `len(transcripts) == len(planned_files)` and the chapter-id set matches the plan. Sort by `chapter_id` for determinism. *Correction to the current code's comment:* `_transcribe_all`'s docstring claims reordering is needed because "chapter ids drive the spoiler filter", but `assemble_book` already sorts internally (`chapter_detect.py:69`) — the timeline is safe regardless of arrival order. What actually depends on ordering is `parts[0].transcript.model` (`ingestion.py:99`) and warning order. Sort for determinism and reporting; assert completeness for correctness.
- **Progress via `stream_mode=["updates","custom"]`** with `get_stream_writer()`, replacing the `on_stage(stage, detail)` callback (`ingestion.py:22`). This gives structured per-file payloads instead of a formatted string, and no callback threaded through every function. It makes `JobRecord.progress` (`job_service.py:53-64`) stop being "coarse by design" — 3-of-12-files becomes expressible.
  **Be clear about what it does not replace:** the frontend polls `/jobs/{id}` every 2s across a process boundary (`frontend/app.py:316`), so the SQLite `UPDATE` per event stays. The consumer loop just moves from a callback to `for mode, chunk in graph.stream(...)`. Name the nodes to match `job_service.STAGES` (`transcribing`/`validating`/`chunking`/`embedding`/`indexing`) so `frontend/format.py:10-32` needs no change.
- **`interrupt()` for chapter-boundary confirmation.** `detect_chapters` (`chapter_detect.py:34-56`) asks for this itself: *"Chapter ids drive the spoiler filter, so a wrong boundary leaks content. This result should be presented to the user for confirmation rather than trusted outright."* It runs before transcription, so re-execution on resume costs a regex pass — important, because **`interrupt()` re-executes the node body from the start on resume.** (Do not put `interrupt()` inside `transcribe_file`, or resuming re-transcribes.) This is a far better interrupt than the quality gate, which has never fired on real input and has no remediation to offer.
- **Keep `ingest_book` as a thin wrapper** so `routes.py:213` and the 2 stub tests (`test_routes.py:254`, `:346`) keep working.
- **Create `tests/test_graphs/test_ingestion_graph.py`**, porting the 3 tests from `test_transcription.py:290/342/373` and adding: `max_concurrency` is passed; the fan-in completeness invariant; a failing file routes to `halt_for_resume` and indexes **nothing**; resume re-transcribes only the failed file (V14).

**Gate:** 39 transcription tests unchanged; a 3-file book produces **byte-identical chunks**; `assert_retrieval_order` still passes; `max_concurrency` asserted; a failing file indexes nothing; resume re-transcribes only the failed file.

---

### Phase 9 — LangSmith evaluation + answer quality

**Goal:** adopt LangSmith's evaluator framework offline, and finally measure answer quality and the spoiler filter.

**Steps:**

1. **New modules:** `evaluation/langsmith_dataset.py` (`as_examples(dataset)` offline, `push(dataset, client)` online) and `evaluation/evaluators.py` (adapters only). **`evaluation/metrics.py` and its 16 hand-worked tests are not touched** (§4.1(d)).
2. **Run offline:** `evaluate(target, data=[...], evaluators=[...], upload_results=False)` (V12). Keeps CI private and needs no key. Add a **guard test** that every eval test passes `upload_results=False` — the incident recorded in `conftest.py:15-29` was one developer's traces; `upload_results=True` would upload a whole labelled dataset.
3. **Dataset layout:**
   ```
   inputs   = {question, query_type, until_chapter, until_time_seconds}
   outputs  = {answer_spans: [{chapter_id, start, end}], expected_answer, must_include: [...]}
   metadata = {book_id, fixture, notes}
   ```
   Relevance is **not** a stored label — it is computed by `is_relevant(chunk, question)` (`evaluation/dataset.py:38-50`). **Keep that function as the single shared oracle** and call it from the evaluator. Never duplicate the overlap rule. `validate_dataset` runs before every experiment.
4. **Keep MLflow** (V12: `upload_results=False` persists nothing). Division of labour: **LangSmith owns per-example scoring; `evaluation/tracking.py` owns the durable record** and the `per_question.txt` artifact, which is the only thing that says *which* questions failed. Write exactly one bridge — `log_experiment_results(ExperimentResults)` replacing `_log_one`'s hand-built dict with an aggregation over evaluator keys. Do not make MLflow the evaluator or LangSmith the store.
5. **Keep `pair_by` / `format_ablation`** for ablations (V13). But **fix `sweep.py:99`**: `better` is `treatment.mrr > baseline.mrr **or** classifier_accuracy > baseline`. As a human-readable line that is fine; as a go/no-go gate it is a rubber stamp — an arm where MRR fell and classifier accuracy rose reads as "improved". Require both, or split the verdict.
6. **`random_hit_at_k` stays a first-class metric**, with `lift@k = hit@k - random@k` per example (mirroring `tracking.py:74`). The target must return `corpus_chunks`. Add `lift@1 > 0` as an assertion-grade gate — it is the only retrieval number on this dataset that means anything alone.
7. **Answer-quality evaluators** in `evaluation/answer_evaluators.py`, importing from `app/nodes/generation/self_check.py` — no reimplementation, no judge, CI-safe:

   | Evaluator | Built on | Gate |
   |---|---|---|
   | `citation_validity` | `check_citations_exist` (`:73`) | **Hard: 1.00 always.** An invented citation is a bug, not a score |
   | `spoiler_compliance` | `check_spoilers` (`:90`) | **Hard: 1.00 always** |
   | `citation_coverage` | `citation_coverage` (`:107`) | mean ≥ `min_citation_coverage` (0.5); no per-question regression |
   | `citation_span_alignment` *(new)* | `citations` (`:48`) + `is_relevant`'s overlap rule | Reported. **The interesting one:** maps each `[chN M:SS]` back to the context chunk that produced it (compare via the chunk, since the header floors `int(start_time)`) and tests overlap against `answer_spans`. Every existing metric asks "could retrieval have found it"; this asks "does the answer cite a passage that actually contains it" — the closest thing to faithfulness available for free |
   | `key_fact_recall` *(new)* | `must_include` | Reported, with an explicit verbosity-gameable caveat |
   | `refusal_rate` (summary) | `looks_like_refusal` (`:119`) | **Not optional.** A model refusing everything scores 1.00 on validity and compliance and is accepted by `self_check` without citations (`:215`, `:224`). Print it beside every faithfulness number — same discipline as printing `random_hit_at_k` beside `hit@k` |

8. **Judge-based faithfulness: opt-in only**, behind `--judge`, never in CI, reusing `check_grounding` (`self_check.py:150`) — already the honest form, since the model *locates* support and the quote is verified in code. **Do not add a second judge.** Always report `claims_examined` next to `unsupported_claims` so a judge returning zero claims cannot look perfect.
9. **Two-mode harness.** `evaluation/runner.py` currently calls nodes by hand (`:113`, `:114`, `:118`) and never the compiled graph, so the spoiler filter, `context_assembly`, `generate`, `self_check` and the requery loop are all unmeasured. Add a second mode without breaking continuity:
   - **`retrieval` mode** — the existing fixed-depth-10 path, unchanged, experiment `voxsearch-retrieval`. Preserves comparability with every decision already made
   - **`pipeline` mode** — invokes the **compiled graph**, new experiment `voxsearch-pipeline`, own metric family: `answer_hit`, `context_precision`, the four citation/spoiler metrics, `requery_rate`, `retry_rate`, `disclaimer_rate`, `no_content_rate`, `top_k_chosen`, `chunks_shown`
   - **Never in the same table.** Through the graph, `analyse_query` sets `top_k` to 3/5/8/15 (`query_analysis.py:22-31`), so `relevances` is `top_k` long and `hit@5 == hit@3 == hit@10` for a factual-narrow question. **Every historical MLflow number becomes incomparable.**
   - To force a fixed depth through the graph for one apples-to-apples run, use `context_schema`/`Runtime` with a `retrieval_depth_override` read by `analyse_query`. **Injecting `top_k` into initial state does not work** — `analyse_query` unconditionally overwrites it (`query_analysis.py:101-105`)
   - Use `progress_variants` from Phase 0 so the spoiler filter is finally measured
   - Keep it LLM-free by default using the recording fake, and **be explicit about what that measures**: citation validity, spoiler compliance, coverage arithmetic, `cited_references` filtering and self-check wiring are properties of the *pipeline*; faithfulness and `key_fact_recall` are properties of the *model* and need `--real-llm`. Conflating them produces faith-based numbers with a green tick
   - Rename `mean_seconds` → `seconds_per_query_pipeline` and never compare it to the retrieval-mode figure
10. **Pin the SDK:** one CI test running `evaluate` offline with 2 synthetic examples and a trivial target, asserting the returned scores. `upload_results` is flagged beta by its own SDK.

**Gate:** offline smoke test passes; hard gates at 1.00 for `citation_validity` and `spoiler_compliance`; `lift@1 > 0`.

---

## 7. Verification

### Commands

```bash
.venv/bin/python -m pytest -q                                    # 349 baseline; must stay green
.venv/bin/python -m pytest tests/test_characterization -q
.venv/bin/python -m pytest tests/test_safety -q
.venv/bin/python -m pytest -m requires_ollama -q                 # opt-in, needs Ollama
python -m evaluation.sweep --chunk-sizes 254 --failures
python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank      # re-run after Phase 2
python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis    # re-run after Phase 2
python -m evaluation.sweep --chunk-sizes 64 --ablate-agentic     # Phase 7
```

### Statistical honesty — read before interpreting any number

With **12 questions**, one flip is 8.3 points of hit@1. The 95% binomial interval around an observed 0.75 at n=12 is roughly **[0.43, 0.95]**. Therefore **"the mean did not fall" is not a gate.**

Every gate is built from three ingredients, in descending order of power:

1. **Exact-equality gates on deterministic things** — where all the real power lives. Free, and immune to sample size. This is why Phase 2's "retrieval metrics exactly equal" and Phase 4's "bit-identical vectors" and Phase 5's "byte-identical prompts" are the strongest gates in the plan.
2. **Paired per-question comparison** (McNemar-style). Count questions that got better and worse. Require **zero flips to worse**. Far more sensitive than mean deltas at n=12.
3. **Budget gates** — seconds/query, model calls/query, tokens/query.

**What this dataset cannot detect:** a 5–10 point retrieval regression; any answer-quality regression with confidence; anything about long books. At 274 seconds and 3 chapters there is no chapter-boundary chunk scarcity, no realistic requery pressure, and the 8192-token context budget is never approached — so `context_assembly`'s trimming, one of the more failure-prone paths, is unexercised outside unit tests.

**Fixes, in cost order:**

1. `progress_variants` on the existing 12 — free, ~36 cases, measures the headline feature for the first time. **In Phase 0.**
2. `must_include` key facts — free, first answer-quality signal. **In Phase 0.**
3. Grow the fixture to ~30 minutes / 8 chapters / ~60 questions. The fixture is a JSON segment list (`data/fixtures/kessel_point.json`), so this needs **no audio and no Whisper run** — about a day. **This is the only thing that makes absolute numbers and cross-chunk-size comparisons meaningful.** Not in the current scope; recommend it as a follow-up.
4. One real LibriVox chapter with ~30 hand-labelled questions for external validity. Note the README's warning that synthetic speech transcribes ~3x faster than narration; the same optimism applies to retrieval over clean synthetic text.

**Until (3) exists:** publish every gate as *exact-equality + paired flip counts*, label any mean delta `underpowered`, and **refuse to justify a keep/drop decision on a mean delta smaller than two questions (0.17 on hit@k)**.

---

## 8. Critical files

| File | Role in this migration |
|---|---|
| `app/services/llm_service.py` | 271 → ~85 lines. `OllamaLLM` / `structured()` / ContextVar sink → provider factory + `ChatOllama` + `structured_or_none` + `UnavailableChatModel`. **Keep** `parse_keep_alive`, `available()`, `warm()`, `get_llm()` |
| `app/api/routes.py` | `ask_stream` (`:401-471`) goes async; `final.update` (`:443`) is defect #1; the thread (`:456`) and `streaming_to` (`:436`) disappear; `thread_id` lands in `graph_config` (`:352`) |
| `app/graphs/states.py` | `messages` + `add_messages`; the `TURN_SCOPED`/`CONVERSATION_SCOPED` split with `Overwrite([])` that prevents cross-turn leakage |
| `app/graphs/query_graph.py` | Gains `checkpointer=None` (**must** default to None, V2), `spoiler_postcondition` (Phase 0) and `contextualise_query` (Phase 6). Stale comment at `:45-47` |
| `app/services/tracing.py` | 248 → ~110 lines. Delete `LLMCall`/`llm_span`/`_usage`/`_timings` and the thread-hop helpers. **Keep** `configure()`'s env-var discipline — it matters more after migration |
| `app/services/faiss_service.py` | `BookIndex.search` (`:57-85`) is the **single** spoiler enforcement point. Nothing may pass it a caller-supplied cutoff |
| `app/services/ingestion.py` | Transcript cache in `_transcribe_all` (`:140-204`); source of every node in the new ingestion graph |
| `app/services/langchain_adapters.py` | **New.** `VoxEmbeddings` + `BookRetriever` |
| `app/graphs/ingestion_graph.py` | **New.** Phase 8 step 2 |
| `tests/conftest.py` | `ScriptedLLM` (`:69`) → `RecordingFakeChat`; strengthened autouse tracing fixture; `anyio_backend` fixture. **9 test files depend on its recording surface**, so this file gates Phases 2–3 |
| `evaluation/dataset.py` | `is_relevant` (`:38-50`) as the shared oracle; new `progress_variants` / `must_include` fields |
| `app/nodes/generation/self_check.py` | `check_citations_exist` / `check_spoilers` / `citation_coverage` / `citations` / `looks_like_refusal` reused **verbatim** as evaluators |
| `evaluation/runner.py` | The hand-called-nodes path that becomes a two-mode harness |

**Untouched by design:** `app/nodes/chunking/chunk.py`, `app/nodes/embedding/embed.py` (delegated to, never replaced), `evaluation/metrics.py`.

---

## 9. Learnings notes (deliverable)

This is a learning-first project: every concept gets a numbered note in `learnings/`. Existing notes run 00–14 plus 90–92, so new ones start at 15. Write each one as the phase lands, not at the end.

| Note | Covers |
|---|---|
| `15-langchain-interfaces.md` | Why interfaces beat implementations; `Embeddings` / `BaseRetriever` / `BaseChatModel`; what `IDSelectorRange` buys that a metadata post-filter cannot |
| `16-structured-output.md` | Constrained decoding vs tool-calling vs parsing; why `with_retry` could not fix the deterministic-resample bug and `with_fallbacks` could |
| `17-streaming.md` | ContextVar sink → `stream_mode="messages"`; why *every* model call streams and how `langgraph_node` filtering fixes it; why `values` mode fixed the reducer bug |
| `18-checkpointers-and-memory.md` | Threads, turn-scoped vs conversation-scoped state, why reducers accumulate across turns, `Overwrite` |
| `19-tools-and-agency.md` | `ToolNode`/`tools_condition`; why the spoiler cutoff lives in immutable run context and never in a tool signature; why an 8B model choosing control flow is the risk |
| `20-send-and-map-reduce.md` | `Send` fan-out, `max_concurrency`, why `error_handler` does not isolate branches, why a partial book is a spoiler bug |

Also update: `learnings/04-langgraph.md` (checkpointers now exist; the `recursion_limit` reasoning was stale) and `README.md` (test count is 284, actual is 349; new dependencies; the checkpoint privacy note; the cloud-provider option).

---

## 10. If you only do part of this

Ranked by value per unit of risk, for an agent with limited budget:

1. **Phase 0** — the safety net has value even if the migration is cancelled, and it is the only phase that finds bugs by itself.
2. **Phase 1** — fixes a real user-visible bug for −25 lines with **zero new dependencies**.
3. **Phase 2 + 3 together** — deletes ~300 lines of hand-rolled infrastructure and fixes a second real bug.
4. **Phase 8 step 1** (transcript cache) — ~40 lines, no dependency, saves two hours per failed ingestion. Independent of everything else.

Everything after that is composability and new capability. Phases 6 and 7 carry the most risk and deliver the features that were actually asked for.
