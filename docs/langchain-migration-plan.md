# VoxSearch → LangChain + LangGraph migration plan

> **For the agent executing this document.** This is a phased migration plan. Read "How to use this document" and "Non-negotiable constraints" in full before touching any code. Every factual claim marked **[V]** was empirically verified in this repo's venv; V1–V24 on 2026-08-10 and V25–V30 on 2026-08-11. Re-verify with the given command if anything behaves unexpectedly. Phases are ordered by dependency — do not reorder. Each phase has an explicit gate that must pass before the next begins.
>
> **Line numbers drift; symbol names do not.** This document was audited against the tree on 2026-08-11, but four commits had already moved most references. When a `file.py:NNN` reference does not land where it claims, trust the symbol name and grep for it — then fix the number as you pass.
>
> **Correction pass, 2026-08-11 (second audit).** The plan was re-verified end to end against the tree and the venv: the 392-test/13.2s baseline, all eight pinned package versions, all three defects and eleven of the V-claims (V2, V3, V4, V11, V16, V18, V20, V21, V22, V24, V29) were re-confirmed by execution rather than by reading. Seven errors were found and are now fixed in place:
> 1. **§4.3 / §1 contradicted Phase 0** — they said only Phase 6 changes graph shape and that a red tripwire before Phase 6 means "revert", which instructs the agent to revert its own Phase 0 step 4. §4.3 now carries a table of which phase edits which tripwire.
> 2. **Phase 0 step 4 said "update the two exact-order tripwires" — only one changes.** `no_content` is not an answering branch.
> 3. **Phase 0.5 removed `permitted_cutoff` without accounting for its three non-search consumers** (`chunks_visible` in the API, the requery-skip router, and Phase 0's own spoiler gate). This was the one error that fails *silently* and permissively. Phase 0.5 §3 item 3 now splits it into `permitted_selector` / `permitted_count` / `permits`.
> 4. **§9 said new learnings notes start at 15** — `learnings/15-hosted-providers.md` already exists. All eight shift to 16–23. `learnings/` is gitignored (`.gitignore:13`), so no history-based check can catch this; §9 now says to `ls` and raises the "deliverable but untracked" tension for the owner to settle.
> 5. **Two miscitations:** the "quality gate has never fired" claim is at `learnings/13-system-decomposition.md:1217`, not `README.md:557`; the stale `recursion_limit` comment is at `test_query_graph.py:63-64`, not `:58-61`.
> 6. **Phase 0.5's API rename covered the `/books` path but not the `book_id` request *field*.**
> 7. **`ls .venv/bin` does not show "only python, python3, python3.12"** — it holds 63 entries. The substantive claim (no `pip`) is correct.
>
> Everything else in this document checked out, including all four tripwire test names and line ranges, the `book`=444-references-across-32-files count, the 86 Ollama references in `scripts/`, and the two defects it alleges in `evaluation/` (`sweep.py:99`'s `or`, and `runner.py:114` searching with no cutoffs).

---

## 0. Execution record (updated 2026-08-12)

**Done, at least in part, in every phase:** **0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9**. Suite at
**578 tests, ~17s, no model call** (was 392). Branch `refactor/langchain-migration`.

**Phase 7 is now complete apart from its ablation:** the tools, four spoiler layers, budget-first
router and the compiled loop all exist and are tested. What is missing is the *measurement* that
would justify turning it on — `--ablate-agentic`, `no_tool_call_rate`, `mean_chunks_seen`, and cost
per query. It ships off, as every unmeasured LLM stage in this project does.

**Phase 6 caveat:** the checkpointer, the separate database and the turn-scope discipline are done
and tested. `contextualise_query`, the `messages` channel and the history spoiler guard are not —
they need an append-only message history, and adding that before the scope discipline it depends on
would have been backwards.

**All three defects from §1 are now fixed.** Defect #1 in Phase 1, #2 in Phase 2, and #3 in Phase 8
step 2 — one failed file no longer discards the transcripts that succeeded, and a partial book is
never indexed.

**Not started:** Phase 10, and Phase 9's LangSmith-SDK adoption (steps 1-4 and 10 —
`langsmith_dataset.py`, `evaluators.py`, the `evaluate(...)` offline call and its guard test).
Steps 6-9 landed without it: the evaluators and the pipeline mode are the part that produces
numbers, and they needed no new dependency.

**Phase 7 caveat:** the tools, the four spoiler layers and the budget-first router are built and
tested, but they are **not yet wired into a running agent graph** — no `START -> agent <-> tools`
loop is compiled, and `enable_agentic_retrieval` gates nothing yet because nothing reads it. The
safety machinery is the part that had to be right first; assembling the loop and the ablation
(`--ablate-agentic`, `no_tool_call_rate`, `tool_choice` forcing the first hop) is what remains.

Phase 0.5 is complete: vocabulary, the SQLite migration with its down-migration, both API
compatibility surfaces, `content_type`/`progress_mode`, episodic per-chapter timelines, mode-aware
`assert_retrieval_order`, and the `permitted_cutoff` split into `permitted_selector` /
`permitted_count` / `permits` over one `permitted_ranges` derivation backed by `IDSelectorOr`.

### Corrections earned by phases 4, 5 and 9-step-5

10. **Phase 5 has five prompt sites, not four** — the document omits `requery.py`. And the hazard
    it names is absent: **zero literal braces** in all five constants, and 0 of 611 stored chunks
    contain one. The live exposure is the opposite direction — every *interpolated* value is user-
    or model-controlled, and the nastiest is `check_feedback`, which `self_check.describe()`
    assembles from model output and invented citation markers on the retry path. All are passed as
    template variables and five tests pin it.
11. **Phase 5 cannot deliver "prompts rendered as their own LangSmith runs".** That needs the
    template inside the runnable chain (`PROMPT | model`), and the chain cannot be the call path
    while the seam's contract is "never raise, return an empty string". It delivers inspectability
    and `.partial()`; the code says so rather than implying otherwise.
12. **Phase 4's `Embeddings` round-trip is lossless, and this was worth checking.** `embed_query`
    is typed `-> list[float]`, forcing float32 → Python float → float32 on the query path. It is
    bit-identical (`tobytes()` equal, asserted), because a float32 is exactly representable as a
    float64 — but the whole Phase 4 gate rests on it, so it is a test rather than a comment. It
    remains pure waste on the *indexing* path, so `ingestion.py` still calls `encode_chunks()`
    directly.
13. **Phase 4 needs no `Services.retriever_for` LRU.** That LRU exists to avoid re-reading FAISS
    from disk; a retriever is a thin wrapper over an index the existing cache has already returned,
    so caching it caches nothing and adds a second invalidation path.
15. **Phase 8 step 2's `interrupt()` and checkpoint-resume have an unlisted dependency on Phase 6.**
    Both need a durable saver. The graph shape, the fan-out isolation and `halt_for_resume` do not,
    and were built; the two checkpointer-dependent items were not. Worth noting that the *user-visible*
    resumability is already delivered without either — re-running is the resume, because step 1 put
    the transcripts on disk.
16. **The fan-in reloads transcripts from the cache, which couples the graph to it.** That is the
    intended design (V23: keep transcripts out of state, and the plan says the cache and the
    checkpointer become the same substrate) but it has a sharp edge: a transcriber declaring no
    `transcript_model` disables the cache and strands every branch's work. A missing attribute must
    not become a failed ingestion, so an undeclared mode now falls back to a stable placeholder key.
17. **Do not let the `max_concurrency` test assert only an upper bound.** `max(peak) <= cap` passes
    just as happily when the fan-out has stopped being concurrent at all — which is the 1.44x
    regression wearing the cap's clothes. Assert equality. Measured here: observed peak tracks the
    cap exactly at 1, 2 and 4, with wall time scaling accordingly.
19. **Do not do the rename with `tokenize`.** `untokenize` reformats — it stripped indentation and
    added trailing whitespace across all 66 files, making the diff unreviewable. Word-boundary regex
    preserves formatting exactly, and `\bbook\b` already cannot match inside `audiobook`,
    `bookkeeping` or `Textbook`, so the exclusion list the plan warns about is free.
20. **The mechanical pass will edit a prompt and a user-facing regex, and only one of those is
    caught by a test.** `query_analysis`'s system prompt gained five characters (the Phase 5 golden
    caught it). `r"\bwhole (book|story)\b"` classifies broad questions from *what a listener
    types* — renaming it to `content` would have silently stopped matching, visible only as a
    top_k regression. Both reverted; the regex now accepts either word.
21. **The SQL schema lives in a triple-quoted string**, so any prose-vs-code heuristic will treat
    it as prose. And the migration must run *before* `executescript(SCHEMA)`: otherwise
    `CREATE TABLE IF NOT EXISTS content` builds an empty table beside the populated `books`, and
    the library reads as empty with nothing raising.
23. **Today's API cannot express the permitted *set* that motivates `IDSelectorOr`.** A single
    `(until_chapter, until_time_seconds)` bound is always a prefix, even under `episodic` — the
    substantive difference there is that the time bound is per-chapter rather than
    content-absolute. The range machinery is still the right shape (it makes a set-based API a
    change to one method rather than to every consumer, and the *predicate* is already correct),
    but the multi-range path is exercised by tests that construct the set directly rather than by
    any code path a user can reach today. Worth knowing before treating `IDSelectorOr` as covered
    in production.
24. **`ALTER TABLE ... ADD COLUMN` needs its own migration step.** `CREATE TABLE IF NOT EXISTS`
    cannot add a column to a table that already exists, so a database migrated before
    `content_type`/`progress_mode` landed would keep the old shape forever and every read would
    raise. Split out as `add_progress_columns`, idempotent by `PRAGMA table_info`.
26. **A canned-citation test double cannot measure `spoiler_compliance`.** The default
    `RecordingFakeChat` answers with a fixed `[ch1 0:12]`, so on tight progress bounds it emits a
    marker past the cutoff and the metric comes out at 0.97 — measuring the fake. The pipeline is
    correct throughout: `self_check` flags it, generation retries, and the answer ships
    **disclaimed** with the citation still present, which is the documented degradation. Use a
    context-echoing model for the clean half, exactly as `tests/test_safety` already does, and keep
    the hard-coded one for a test that proves the gate *can* fail.
27. **`no_content` does not fire for a progress variant sitting before its answer span.** It fires
    only when retrieval returns nothing, and every earlier chunk is still retrievable — the
    dataset docstring says so. Evidence that the bounds reached the graph is that bounded variants
    see *fewer chunks*, not that any returns `no_content`.
29. **V30 is stricter than it sounds: a `@tool` with a `ToolRuntime` parameter cannot be invoked
    standalone at all**, not merely `ToolNode`. `tool.invoke(..., context=...)` raises a pydantic
    "Field required" for `runtime`, because the runtime is populated by the graph. Every tool test
    must route through a compiled graph — testing them outside one is testing a configuration that
    never runs.
31. **The cross-turn accumulation test cannot assert on error *counts*.** Different questions
    legitimately produce different warnings, so comparing turn 2's count against turn 1's fails on
    a *correct* implementation. The signature of accumulation is **duplication** — the same
    fail-open string twice in one turn's list. Verified by removing `Overwrite` and watching the
    test fail with both warnings doubled.
33. **A test double that records only the latest value will pass the wrong assertions.** Twice
    now: `bound_choices` had to become a *sequence* before "forcing is dropped after the first hop"
    could mean anything (the last hop never forces, so recording only the latest made it vacuous),
    and the same shape caught the `max_concurrency` cap test in Phase 8. When asserting that
    something changes *between* calls, record every call.
34. **Phase 9 step 5's `sweep.py` bug is at `:101`, not `:99`** — and it is worse than "a rubber
    stamp" in general: under `or` it is a rubber stamp for *exactly the two ablations this harness
    exists to run*, since reranking moves MRR and classification moves classifier accuracy, so each
    gets a free pass on the other's number. Now four outcomes with both deltas shown, plus an
    explicit `underpowered` label below 0.17 (two questions at n=12), which is §7's rule stated by
    the report itself rather than left to the reader.

**Still open, and worth keeping in view:** defect #3 (`ingestion.py:181` still calls
`future.result()`, so one failed file fails the job) is *not* fixed. Phase 8 step 1 makes the retry
cheap rather than making the job resumable; step 2 is what actually fixes it.

### Outstanding work this document asked for and did not get

- **Phase 2 step 2's two ablations were not run.** They bill a real account.
  `enable_reranking` and `enable_llm_query_analysis` are therefore still `True` on llama3-era
  evidence that measured both as harmful-or-neutral. §4.2's first rule is still being violated, and
  now knowingly. Run `python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank` and
  `--ablate-analysis` and record the result either way.
- **§9's learnings-directory tension was settled:** the owner chose to keep `learnings/` gitignored
  and keep writing the notes. Notes `17-structured-output.md` and `18-streaming.md` exist on disk and
  are deliberately not committed. Note 16 is still Phase 4's.

### Corrections earned by execution

1. **V31 — `langchain-openai` does *not* replace `strict_json_schema`.** §8 asked for this to be
   established rather than assumed; it now has been. `with_structured_output(PydanticClass)` passes
   the class through to `openai.lib._pydantic.to_strict_json_schema`, which sets
   `additionalProperties: false`, promotes every property to `required` — and strips only **`None`
   defaults**. It leaves `minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `minItems`,
   `maxItems` in place, all of which strict mode rejects. The four current schemas carry none of
   them, so the two rewrites agree today and would keep agreeing until the first constrained field
   400s in production. **Keep `strict_json_schema` and pass the rewritten dict.** Verified: the wire
   shape is byte-equivalent to the old client's, with langchain lifting the schema's `title` out to
   become `name` exactly as `schema.__name__` did.
2. **V32 — a dict schema disables LangChain's validation.** With a dict rather than a class,
   `with_structured_output` json-loads and returns whatever arrived: a reply that parses but violates
   the schema comes back as `parsed={'wrong': 'x'}` with `parsing_error=None`. `structured_or_none`
   must call `schema.model_validate` itself; that call is what makes a schema violation retryable.
   This is the price of V31 and it is worth paying, but it is a trade rather than a free win.
3. **V33 — truncated output is parsed leniently, so `finish_reason` is the only signal.**
   `{"query": "half` (unterminated) comes back as `parsed={'query': 'half'}` with no error.
   `include_raw=True` is therefore mandatory, not stylistic. A refusal likewise arrives as
   `raw.additional_kwargs["refusal"]` with empty content, failing parsing for an incidental reason.
4. **Phase 2 step 6's `with_fallbacks` snippet does not work as written.** `with_fallbacks` routes on
   exception *type*, and with `include_raw=True` a parse failure is not an exception — so the
   fallback never fires on the case it was added for. Drop `include_raw` and it fires on transport
   failures and refusals too, both of which must stop after one call (Phase 0 step 3 pins exactly
   that). Three of four stop conditions are not exception types. **Write the ladder out.** The
   substance the plan wanted — attempt 2 is a genuinely different sample — is preserved via a new
   `llm_resample_temperature` setting; `with_retry()` would still have been actively harmful.
5. **Phase 1 step 4 was wrong to delete the `queue` import at that point.** Tokens are produced in
   the executor thread running the sync `generate` node while the endpoint coroutine is suspended, so
   with the sink still in place (step 6, correctly) they need somewhere to land. Deleting the queue
   buffers every token until `generate` returns — and **no test catches it**, because the SSE golden
   is collapsed to transitions and the collapsed shape is identical either way. Phase 1 used an
   `asyncio.Queue` plus a producer task; Phase 3 then removed both, because messages mode delivers
   tokens through `astream` itself. The endpoint is simpler after Phase 3 than before Phase 1.
6. **V34 — `stream_mode="messages"` needs a test double that implements `_stream`.** LangGraph's
   messages mode listens to `on_llm_new_token`, so a fake implementing only `_generate` produces a
   silently empty token stream. `RecordingFakeChat` implements both and calls the run manager.
7. **A test double must override `model_copy` to return itself.** `structured_or_none` re-points the
   model at the judging model and, on a resample, at a higher temperature — both via `model_copy`. A
   real copy sends every judging-stage recording to an object the test never sees, so
   `scripted_llm.prompts` silently observes only the completion and ~30 assertions quietly stop
   testing anything. This bites the `CountingFake` in `tests/test_safety/` the same way.
8. **Phase 2's `grep -rin "ollama\|llama" app/ tests/ scripts/` gate cannot return nothing**, and
   should not. `scripts/`, config and docs are clean, but §4.2 requires the *measurement*
   attributions to survive — "measured on llama3 8B" is the caveat that stops those numbers being
   read as current. Four such comments remain, plus one test asserting the provider is rejected.
9. **The learned temperature rejection was nearly lost.** Phase 2 step 4 says "honour
   `openai_send_temperature`", which reads as sufficient but is not: the flag needs a human to
   already know, and without the learned retry a reasoning model degrades every question to passages
   with only a log line. Reimplemented as `_settled` / `_retry_without_temperature` over a
   module-level set.

---

## 1. Context: why this migration

VoxSearch is an audio RAG application over spoken-word content — audiobooks, podcasts, talks, lecture series: Faster-Whisper transcription → custom timestamp-aware chunker → FAISS `IndexFlatIP` → LangGraph query graph → OpenAI generation, producing answers with `[chN M:SS]` citations back to the source audio. FastAPI + Streamlit + SQLite. Baseline: **392 tests collected, all passing in ~14s, no LLM call or model download required.**

The domain vocabulary is still book-shaped (`book_id`, `BookIndex`, `assemble_book`) while the indexed library already is not — `faiss_store/` holds `the-odyssey` and `romeo-and-juliet` beside `doac-quits` and `doac-quitz`, podcast episodes. **Phase 0.5** generalises it.

It works end to end but uses its frameworks at a fraction of their surface:

- **LangChain usage is zero.** `grep -rn "langchain" --include=*.py .` returns nothing. `langchain-core` 1.5.3 is in the venv only as a transitive dependency of `langgraph` and is never imported.
- **LangGraph is one import.** `app/graphs/query_graph.py:3` — `from langgraph.graph import END, START, StateGraph`. That is the entire surface in `app/`. `compile()` at `:168` takes no arguments: no checkpointer, no store, no cache. `langgraph-prebuilt` 1.1.0 (`create_react_agent`, `ToolNode`, `tools_condition`, `ToolRuntime`) is installed and entirely unused.

Three concrete defects follow from that, and fixing them is a large part of this plan's value:

1. **`app/api/routes.py:444`** rebuilds final graph state with `final.update(payload or {})` while consuming `stream_mode="updates"`. Because `requery_history` and `errors` are declared `Annotated[list[str], operator.add]` (`app/graphs/states.py:41,51`), the shallow merge makes them **last-writer-wins instead of accumulating**. `/qa/ask` and `/qa/ask/stream` therefore return different `warnings` for the same question. No test catches this — the equivalence test at `tests/test_api/test_routes.py:170` compares only 5 fields.
2. **`app/services/llm_service.py:514`** (`OpenAILLM.structured`) retries structured output in a `for attempt in (1, 2)` loop that re-sends the byte-identical `messages` built once at `:505`, at `llm_temperature = 0.0` (`app/config.py:134`). The resample is deterministic, so the retry cannot possibly succeed where the first attempt failed. The same bug sits in `OllamaLLM.structured` at `:282`, which Phase 2 deletes outright.
3. **`app/services/ingestion.py:181`** calls `future.result()`, which re-raises, so one failed file fails the entire job. A 12-file audiobook that fails on file 11 re-transcribes everything — about two hours at the measured 5.6x realtime. `learnings/04-langgraph.md` already identifies this gap: *"no way to resume a partially-completed run. That last one matters for a 40-minute ingestion job that dies at the embedding step."*

Additionally, `session_id` is threaded through `app/api/models.py:68`, `app/graphs/states.py:25` and `app/api/routes.py:365` and **read by no node** — there is no multi-turn conversation anywhere, server-side or client-side. Streamlit's history (`frontend/app.py:167`) is display-only and never transmitted (`frontend/api.py:80-90`).

### Organizing principle

**Adopt LangChain's interfaces, not its default implementations.**

Wrap the existing, measured logic in `Embeddings`, `BaseRetriever` and `BaseChatModel` so everything composes with LCEL, traces automatically in LangSmith, and works with LangGraph prebuilts — while the custom chunker, the `IDSelectorRange` spoiler filter and the deterministic self-check survive intact.

This has a practical consequence the executing agent must understand: **phases 1–5 change no graph node names.** The four graph-shape tripwire tests (§4) therefore pass untouched through those phases. If a tripwire goes red **during phases 1–5**, you have changed graph shape by accident — **stop and revert; do not edit the test.**

**Two phases do change graph shape, both deliberately, and both edit a tripwire in the same commit as the node:** Phase 0 step 4 adds `spoiler_postcondition`, and Phase 6 step 9 adds `contextualise_query`. Outside those two commits the rule above is absolute. An earlier draft of this document said "if a tripwire goes red before Phase 6, stop and revert" and separately that "only Phase 6 legitimately changes graph shape" — followed literally, that instructs the agent to revert its own Phase 0 work. Phases 0 and 6 are the exceptions; nothing else is.

### Decisions already taken by the project owner

| Decision | Choice | Implication |
|---|---|---|
| Provider | **OpenAI only.** `gpt-4o` answers, `gpt-4o-mini` judges (`config.py:111-112`). The Ollama path is deleted, not retained | Tool calling is native and needs no model change. There is **no** no-cloud guarantee any more; the privacy discipline is now "the flag says what leaves," not "nothing leaves" |
| Tool calling | **First-class production requirement** | Phase 7 is in scope, not optional. Ships behind a flag with measurement, but designed as a supported path |
| Content model | **Generic spoken-word audio**, not audiobooks | Phase 0.5 renames `book` → `content` and adds per-content `progress_mode` |
| Multi-turn | LangGraph checkpointer + `thread_id` | Must be **durable** (SQLite now, Postgres-ready), not `InMemorySaver` |
| Ingestion | Transcript disk cache first, then the graph | Two independently shippable steps |
| Verification | Characterization goldens + spoiler-leak gate + the two free dataset fields | Phase 0 blocks everything else |

**Target outcome:** all three defects fixed, the Ollama path and the hand-rolled OpenAI client both gone, plus generic content types, durable multi-turn conversation, tool-calling retrieval, resumable ingestion, and an MCP server. The line-reduction figure in the original draft (−200) predates the OpenAI provider and must be re-derived against the current 679-line `llm_service.py`.

---

## 2. How to use this document

1. **Work on a feature branch.** The repo convention (per project memory) is: always branch before working, never commit to `main`. Current branch at time of writing is `refactor/langchain-migration`. Create a new branch off `main` for this work.
2. **Run the baseline first:** `.venv/bin/python -m pytest -q` must show 392 passing before you start. If it does not, stop and report.
3. **Do one phase per commit** (or per small commit series). Do not begin a phase until the previous phase's gate passes.
4. **Phase 0 is mandatory and blocking.** It builds the safety net that makes every later phase verifiable. Do not skip it, and do not interleave it with later phases.
5. **The venv has no `pip`** — it is uv-managed. `ls .venv/bin | grep -x pip` returns nothing; the directory itself holds 63 entries (`pytest`, `fastapi`, `mlflow`, `streamlit`, the CTranslate2 converters and so on), so do not use its contents as a signal that the venv is bare. Install dependencies with `uv pip install` or the project's usual mechanism, and add the pin to `requirements.txt` with a comment explaining why, matching the existing house style (see the `langsmith` comment at `requirements.txt:5-6`).
6. **This is a learning-first project.** Every new concept gets a numbered note in `learnings/` (see §9). This is a deliverable, not optional polish.
7. **When a claim marked [V] matters to a decision you are about to make, re-verify it.** Framework behaviour changes between versions.

---

## 3. Verified environment facts

All verified in this repo's venv: `langgraph 1.2.10`, `langchain-core 1.5.3`, `langsmith 0.10.15`, `langgraph-prebuilt 1.1.0`, `langgraph-checkpoint 4.1.1`, `faiss-cpu 1.14.3`, `openai 2.53.0`, `sentence-transformers 5.6.1`.

Several of these **invert the obvious approach**. Read them before designing anything.

| # | Verified fact | Consequence for this plan |
|---|---|---|
| ~~V1~~ | ~~`llama3:latest` reports `capabilities: ['completion']`~~ | **Historical — no longer applies.** This recorded that Llama 3.0 could not call tools, making a model pull a prerequisite for Phase 7. `llm_provider` now defaults to `openai` with `gpt-4o`, which calls tools natively, and Phase 2 deletes the Ollama path entirely. **Phase 7 has no model prerequisite.** Retained only so a reader of the git history knows why the original plan opened with `ollama pull` |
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
| V19 | `stream(..., subgraphs=True)` yields `((namespace,), {node: update})` — different tuple arity. With `subgraphs=False`, inner node names vanish entirely | Subgraphs would break the stage-event loop at `routes.py:441-445` outright, or collapse the SSE stream from 7 stage events to 3. See §5 (declined) |
| V20 | `init_chat_model` is **not** in `langchain-core`; `langchain.chat_models` is `ModuleNotFoundError`. Re-verified 2026-08-11 | Still true, but **moot**: with OpenAI as the only provider there is nothing to switch between. Instantiate `ChatOpenAI` directly; do not build the factory the original draft recommended |
| V21 | `StateGraph.compile()` accepts `checkpointer`, `cache`, `store`, `interrupt_before`, `interrupt_after`, `debug`, `name`, `transformers` | All the machinery is available; none is used today |
| V22 | `langgraph.types` exposes `interrupt`, `Send`, `Command`; `langgraph.prebuilt` exposes `ToolNode`, `tools_condition`, `InjectedState`, `InjectedStore`, `ToolRuntime`, `ValidationNode`, `create_react_agent` | Confirmed importable. `create_react_agent` still imports without a warning in this venv, but its LangChain 1.x home is `langchain.agents.create_agent`, which needs the extra `langchain` package |
| V23 | The checkpoint serializer handles `np.ndarray` natively, but **`tuple` deserializes as `list`**, and frozen dataclasses emit `Deserializing unregistered type ... will be blocked in a future version` | Keep `Transcript`/`BookPart` out of checkpointed state and reconstruct at the fan-in |
| V24 | There is **no pytest config file** anywhere in the repo — no `pytest.ini`, `setup.cfg`, `pyproject.toml` or `tox.ini`. `anyio` ships a `pytest11` plugin. Re-verified 2026-08-11 | Phase 0 must add one for markers (`requires_openai`, `slow`) and an `anyio_backend` fixture. **Do not add `pytest-asyncio`** |
| V25 | A parameter typed `runtime: ToolRuntime` is **stripped from the model-visible schema** — a tool declaring `(n: int, runtime: ToolRuntime)` reports `args == ['n']` | Phase 7 layer 1 works as designed: the spoiler cutoff cannot appear in model-generated JSON |
| V26 | `@tool(response_format="content_and_artifact")` returning `(str, list[dict])` produces a `ToolMessage` whose `.content` is the string the model sees and whose `.artifact` carries the structured list it **never** sees | Chunk records can ride the agent path without entering the prompt or the token budget |
| V27 | The artifact is recoverable from final graph state by walking `messages` for `ToolMessage.artifact` | `spoiler_postcondition` can inspect agent-path evidence. Without this, Phase 7's layer 4 asserts over an empty `context_chunks` |
| V28 | The artifact survives a checkpointer round-trip through `get_state` with `list`/`dict` types and `position` intact | Safe under Phase 6. Per V23's tuple→list caveat, keep artifacts as **lists of dicts**, never tuples |
| V29 | `faiss.IDSelectorOr` composes `IDSelectorRange`s and filters **exactly inside the scan**: `IDSelectorOr(range(0,2), range(5,7))` over a 10-vector index returned exactly `{0,1,5,6}`. `IDSelectorArray`, `IDSelectorBatch`, `IDSelectorNot`, `IDSelectorAnd` are also present in faiss-cpu 1.14.3 | **The "exact and free" filtering property of §4.1(b) generalises beyond a prefix.** This is what makes `episodic` progress possible in Phase 0.5 without falling back to the metadata post-filtering that §4.1(b) forbids |
| V30 | `ToolNode.invoke` called outside a compiled graph raises `ValueError: Missing required config key` | Phase 7's tool tests must exercise `ToolNode` through a compiled graph, not standalone |

---

## 4. Non-negotiable constraints

### 4.1 Code that must not be replaced

**(a) `app/nodes/chunking/chunk.py` (365 lines) — the timestamp-aware chunker.**

`_concatenate` (`:267`) builds one flat string per chapter plus per-segment character spans. `_covering` (`:304`) bisects any character range back to the ASR segments it touches, which is where `Chunk.start_time` / `end_time` come from. `_silence_boundaries` (`:291`) hard-splits on ≥2s acoustic gaps. `_split_oversized` (`:162`) splits only between words because WordPiece is word-local — with a documented incident: a chunk budgeted at 254 tokens re-tokenised to 255 and failed an ingestion at chunk 148.

**Never replace this with `RecursiveCharacterTextSplitter` or any LangChain text splitter.** Concretely lost: citation markers (`context_assembly.py:17`), chronological context ordering (`:21`), audio seek references (`:66-67`), self-check citation matching (`self_check.py:79`), index duration stats (`faiss_service.py:93`), the spoiler filter's monotonicity precondition (`assert_retrieval_order`, `faiss_service.py:109`), and the **time-anchored evaluation ground truth** at `evaluation/dataset.py:38-50` (chunk relevance is judged by time overlap precisely because chunk ids change whenever chunk size changes, which is what the harness sweeps).

**(b) The spoiler filter mechanism.**

Chunks are stored in `(chapter_id, start_time)` order, so listener progress collapses to one integer via two `bisect_right` calls (`faiss_service.py:49-55`), applied with `faiss.IDSelectorRange(0, cutoff)` inside `SearchParameters(sel=...)` at `:71-78`. This is **exact and free** — filtering happens inside the flat scan, so `top_k` is filled from permitted candidates only.

`langchain_community.vectorstores.FAISS` post-filters on metadata, which silently returns **fewer than `top_k`** results whenever forbidden chunks outrank permitted ones. It also pickles by default, which this repo deliberately avoided (`save_index` uses `faiss.write_index` + hand-written JSON). **Keep `IndexFlatIP` + in-scan ID selectors. Do not adopt LangChain's FAISS wrapper.**

**This constraint survives Phase 0.5, and that is not obvious.** Generalising to podcasts breaks the assumption that permitted content is a *prefix*: a listener who heard episodes 1, 2 and 5 has a permitted **set**. The tempting fix is exactly the metadata post-filter this section forbids. It is not needed — V29 verifies that `faiss.IDSelectorOr` composes several `IDSelectorRange`s and still filters **inside the scan**, exactly. Because chunks stay sorted by `(chapter_id, start_time)`, each chapter occupies a contiguous range, so a permitted set is always a union of ranges. Phase 0.5 replaces `ContentIndex.permitted_cutoff()` with `permitted_selector()` on that basis — plus a `permitted_count()` and a `permits()` predicate for the three consumers outside retrieval that need the region as a number or a membership test rather than as a faiss object (see Phase 0.5 §3 item 3; getting this wrong is a *silent, permissive* failure). **The property being protected is "filtering happens inside the flat scan," not "the selector is a single range."**

**(c) The deterministic self-check (`app/nodes/generation/self_check.py`).**

Three of four checks are pure code: `check_citations_exist` (`:73`), `check_spoilers` (`:90`), `citation_coverage` (`:107`). Only grounding uses the model, and it is **extractive** — the model locates verbatim support, then the quote is verified against the context in code (`check_grounding`, `:150`).

The original justification was that measurement showed *an 8B model asked for a verdict returns the agreeable one*. **That was measured on llama3 8B and has not been re-measured on `gpt-4o`** — treat it as history, not as a current claim about the model in use. The design stands regardless, and on a stronger ground: a verdict is unfalsifiable, whereas a located quote can be checked against the source in code. Keep the extractive form because it is verifiable, not because the model is weak. **Do not replace with an LLM-as-judge.** These functions become the evaluators in Phase 9.

**(d) `evaluation/metrics.py`** — 79 lines with 16 tests whose expected values are worked out **by hand**, with a module docstring explaining why: a metric bug invalidates every conclusion and never announces itself. `random_hit_at_k` (`:62`) is analytic via `math.comb`, not sampled. **Do not migrate these to framework built-ins.** They are the asset.

### 4.2 The measurement culture

**Read this section carefully — the current code no longer follows the rule it describes, and that is the point.**

The measured findings, both on **llama3 8B**, on the Kessel fixture:

- **Reranking** moved hit@1 from 0.75 → 0.50 and MRR from 0.88 → 0.61 while adding 14.4s per query, because an 8B model labelled a chunk with 0.126 cosine similarity as directly answering the question.
- **LLM query classification** tied a 0.92-accurate regex exactly (same single miss) at +3.2s — and those regexes were written after seeing the fixture, so the comparison was biased toward them.

On that evidence both flags were `False`. **They are now both `True`** — `enable_reranking` (`app/config.py:162`) and `enable_llm_query_analysis` (`:172`) — flipped on the expectation that a frontier model behaves differently. Their own comments concede the evidence has not arrived: *"Not yet re-measured: run `evaluation.sweep --ablate-rerank` against a real book"* and *"Worth re-running on phrasing they were not written against."*

So the defaults currently run **ahead of** the measurement. Three rules follow:

1. **Every new LLM stage ships behind a config flag, default off, until `evaluation/sweep.py` justifies otherwise.** The two flags above are a live exception, not a precedent. Phase 2 step 2's ablations are **outstanding work, not completed work** — and until they run, neither flag's current value is evidence of anything.
2. **A new LLM stage is also a spend decision.** Every stage now bills per query against a hosted API. `llm_context_tokens` (`config.py:143`) is already described in its own comment as a spend cap. Report tokens and calls per query beside latency and accuracy.
3. When the ablations do run, **record the result either way**. A finding that reranking still hurts on `gpt-4o` is as valuable as one that it helps, and right now nobody knows which is true.

### 4.3 The graph-shape tripwire tests

Four tests in `tests/test_graphs/test_query_graph.py` assert graph structure. **Identify them by name, not by line number** — an earlier draft of this document had three of these four ranges wrong, and following it literally would have edited two unrelated behavioural tests while leaving the real tripwires untouched:

| Test | Location | Asserts | Fragility |
|---|---|---|---|
| `test_graph_exposes_the_expected_nodes` | `:72-81` | Node-set **subset** of 6 names | Adding nodes is safe; renaming/removing these 6 breaks it |
| `test_streaming_yields_one_update_per_node` | `:175-186` | **Exact** happy-path visit order equality, 7 names | Most brittle assertion in the suite. Any inserted/removed/renamed/reordered node fails it |
| `test_empty_branch_skips_assembly_and_generation` | `:259-266` | **Exact** terminal `no_content` branch order, 4 names | Same |
| `test_requery_loop_runs_and_terminates` | `:189-210` | Back-edge traversal counts (`requery` × 2, `faiss_search` × 3) | Pins the `requery → faiss_search` cycle against `max_requeries = 2` |

The 7-name happy-path list is `analyse_query, spoiler_filter, faiss_search, score_relevance, context_assembly, generate, self_check`. **All seven now execute for real:** `enable_reranking` and `enable_self_check` are both `True` (`config.py:162,173`), so `score_relevance` and `self_check` are live stages, not disabled pass-throughs. An earlier draft described them as "present-but-disabled," which was true when written and changes what a failure of this test means — a regression here is now a behaviour change, not just a shape change.

**Guidance for the executing agent:** `test_streaming_yields_one_update_per_node` is not really a shape test — it is a *"no unannounced LLM stage has appeared"* test, and with a hosted provider every unannounced stage also costs money. Its brittleness is its function. **Do not weaken it to a subset check.**

**Exactly two phases legitimately change graph shape, and they touch different tripwires:**

| Phase | Node added | Where | Tripwires that must be edited in the same commit |
|---|---|---|---|
| **Phase 0 step 4** | `spoiler_postcondition` | On the answering branches before `END` (`self_check`→ACCEPT, `disclaim`) | **`test_streaming_yields_one_update_per_node` only** — append `spoiler_postcondition` to the 7-name list |
| **Phase 6 step 9** | `contextualise_query` | Between `START` and `analyse_query` | **Both** exact-order tests — prepend `contextualise_query` to each visit list |

**Phase 0 touches one tripwire, not two.** `no_content` is a terminal branch, not an answering branch, so the `EMPTY` and `GIVE_UP` paths that `test_empty_branch_skips_assembly_and_generation` pins never reach `spoiler_postcondition` and its 4-name list is unchanged. Phase 6's node sits before the branch point, so both lists move. If you decide instead to place `spoiler_postcondition` on the `no_content` branch as well — defensible, since `no_content` also returns an answer, though one with no chunks to leak — then both tests change and you must say so in the commit message. Make that call deliberately; do not discover it from a red test.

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
| **Subgraphs** for retrieval/generation | V19: breaks the stage-event loop at `routes.py:441-445` or collapses the SSE stream 7 events → 3, a user-visible regression, for **zero** new capability. The requery back-edge also crosses the proposed boundary awkwardly. Revisit only when a second consumer genuinely needs retrieval alone |
| `BaseStore` / long-term memory store | Nothing cross-thread to store. Listener progress belongs in `metadata_service.py` as a plain table readable by `/books`; routing it through a graph store to reach HTTP handlers is backwards. V16: no durable store backend installed anyway |
| Node-level `cache` in production | The default `key_func` pickles the whole node input (spoiler-safe but never hits). The tempting narrow `key_func` omitting `until_chapter`/`until_time_seconds` is a **silent spoiler leak** across requests, since one compiled graph is shared per process |
| `langchain-huggingface` / `HuggingFaceEmbeddings` | A `SentenceTransformer` wrapper you already have, and it would take ownership of the `.tokenizer` that the chunker and the context budget both borrow (`embed.py:45-49`, `query_graph.py:129`) |
| `langchain_core.output_parsers` JSON parsers | Strictly worse than OpenAI strict structured outputs (`response_format={"type":"json_schema", …, "strict": true}`, `llm_service.py:506-513`). Parsing a maybe-JSON string is a downgrade from a schema the API cannot violate |
| **External MCP servers as agent tools** (web search, wikis, book/podcast databases) | `check_spoilers` (`self_check.py:90`) validates only `[chN M:SS]` markers parsed out of the answer. External content carries no `chapter_id` or `start_time`, so **every existing spoiler guard is structurally blind to it** — all four Phase 7 layers included. A listener three episodes into a serialised podcast asks what happens to someone and gets an open-web summary, confidently and unguarded. The safety architecture assumes evidence is transcript-anchored; this breaks that at the root rather than at the edges. Revisit only given a way to *prove* external content spoiler-free, which for the open web does not exist. **Exposing VoxSearch as an MCP server (Phase 10) is the opposite direction and is in scope** |
| Converting nodes to `Runnable` classes | LangGraph accepts plain callables. `learnings/04-langgraph.md` names plain functions as a deliberate choice. Ceremony for zero capability |
| Making nodes `async def` | V5: breaks sync `stream()` and ~20 tests. V6: `astream` already gives you async without it |
| `pytest-asyncio` | V24: anyio's pytest plugin is already installed. One `anyio_backend` fixture suffices |
| `interrupt()` at the ingestion quality gate | The gate has never fired on real input (`learnings/13-system-decomposition.md:1217`), and there is no remediation to offer (`whisper_model` defaults to `base`, no larger model configured). Phase 8 uses a **better** interrupt: chapter-boundary confirmation |
| Wrapping `BookIndex` as a `VectorStore` | `VectorStore` pushes toward `add_texts`/`similarity_search` semantics that discard prefix filtering. `BaseRetriever` is the smaller, safer surface |

---

## 6. Phases

### Phase 0 — Safety net (blocking; no new dependencies)

**Goal:** make every later phase verifiable. Nothing else starts until this is committed and green.

**Steps:**

1. **Add a pytest config file** (V24) — `pytest.ini` or `[tool.pytest.ini_options]` in a new `pyproject.toml`. Register markers `requires_openai` and `slow` (both deselected by default) and add an `anyio_backend` fixture returning `"asyncio"`.
   **`requires_openai` is not the free marker `requires_ollama` would have been.** It needs a real key and bills per call, so pin it to `gpt-4o-mini`, hold it to a handful of calls, and never let CI select it without a deliberately provisioned key.

2. **Write two RED tests for the known defects.** They must fail before the fix and pass after.
   - Extend `tests/test_api/test_routes.py:170` (`test_ask_stream_final_payload_matches_the_blocking_endpoint`) from 5 fields to include `warnings`, `requery_count`, `retry_count`. This pins defect #1. **It needs a query where ≥2 nodes write to `errors`** for last-writer-wins to be observable — e.g. a scripted LLM with no `RelevanceVerdicts` handler (so `relevance_score.py:144` appends) followed by the `disclaim` warning (`query_graph.py:98`).
   - A test firing two threads at the `Services.graph` property (`app/api/deps.py:81-85`, unguarded by a lock) asserting one identity.

3. **Introduce the `structured_or_none` seam** in `app/services/llm_service.py`, backed by the existing `OpenAILLM.structured` (`:498`):
   ```
   structured_or_none(model, schema, messages) -> Schema | None
   ```
   **This is the single most important design move in the migration.** Every node's fail-open contract depends on `None` (`query_analysis.py:160`, `relevance_score.py:144`, `requery.py:56`, `self_check.py`), but `.with_structured_output()` **raises**. Putting the retry/None semantics in one function with one golden test means Phase 2 changes one place, not nine.

   Golden tests to pin — the first four were in the original draft, the last three are guards the OpenAI path added and no test currently covers:
   - invalid JSON twice → exactly 2 client calls, returns `None`
   - invalid then valid → 2 calls, returns parsed
   - semantically-invalid-but-parseable → treated as `ValidationError`, retried
   - transport exception → exactly **1** call, returns `None` (no retry, `:529-533`)
   - **`message.refusal` set → exactly 1 call, returns `None`, no retry** (`:541-547`). A refusal is a decision, not a transient parse failure
   - **`finish_reason == "length"` → exactly 1 call, returns `None`, no retry** (`:553-561`). Truncated JSON *looks* retryable but a retry hits the same limit; it is named separately so the diagnosis stays "the answer did not fit" rather than "the model is bad at JSON"
   - the `strict_json_schema()` rewrite is applied to the schema before it is sent (see step 5 below)

   All three of the new cases return `None` on the **first** call. If Phase 2's replacement retries any of them, it has changed behaviour and burned a paid call to do it.

4. **Add the `spoiler_postcondition` node** to `app/graphs/query_graph.py`, on the answering branches before `END`. Asserts every entry in `context_chunks` is inside the permitted region and raises `SpoilerLeak` otherwise. `position` is already carried on every hit (`faiss_search.py:35`). O(k) on ~5 dicts. This guards the pipeline **today** and is the hard gate for Phase 7. Note this changes graph shape — see the §4.3 table for **which** tripwire to edit (Phase 0 touches `test_streaming_yields_one_update_per_node` only) and do it in the same commit.
   **Write it to take a list of chunk dicts, not to read `context_chunks` directly.** Phase 7's agent path never runs `context_assembly`, so a version hard-wired to that one state key silently asserts over an empty list on exactly the path it exists to guard. Phase 7 extends the caller to also pass every `ToolMessage.artifact` (V26–V28); keeping the predicate separate from its input is what makes that a three-line change instead of a rewrite.
   **Express the membership test as a predicate, not as `position < permitted_cutoff`.** Writing the comparison inline against a single integer is the obvious implementation and it is a trap: Phase 0.5 makes the permitted region a *union of ranges* under `episodic`, where "less than a cutoff" is not merely wrong but silently permissive — it admits every chunk of every earlier episode the listener never played. Ask `ContentIndex` whether a position is permitted (`index.permits(position, until_chapter, until_time_seconds)`, the same raw bounds `search` already takes) rather than re-deriving the rule here. Under `linear` that predicate *is* `position < cutoff`, so Phase 0 behaviour is unchanged and Phase 0.5 changes one method instead of hunting for open-coded comparisons. This keeps §4.1(b)'s rule intact: the permitted region is computed in exactly one place.

5. **Create `tests/test_characterization/`** with goldens **inline in the test files** (no snapshot library — at this size inline diffs are what you want to read in review). Each file needs a docstring saying it pins incidentals deliberately. Cheapest seams first:
   - Full `AskResponse` dict for 3 fixed questions via `TestClient` (covers the whole pipeline plus `build_ask_response`, `routes.py:372`)
   - The **exact `final["assembled_context"]` string** — one assertion pinning chunker output, chronological order, dedup, `[chN M:SS]` header format and budget trimming. Highest-leverage golden in the repo
   - Stubbed-client request shape. **Pin the shape the code actually sends, which is OpenAI's, not Ollama's** — an earlier draft pinned `format=<json schema>`, `num_ctx` and `keep_alive`, so it would have passed while an OpenAI structured-output regression went straight through. Pin instead: `response_format` with `"strict": true`, the `strict_json_schema()`-rewritten schema, the judging model (`gpt-4o-mini`), whether `temperature` is sent at all (`openai_send_temperature`, `config.py:123` — newer models reject an explicit one), and the system/user role split. Extend the OpenAI stub in `tests/test_services/test_openai_llm.py`; `FakeClient` (`tests/test_services/test_llm_service.py:18`) is the Ollama stub and dies with `OllamaLLM` in Phase 2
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

8. **Dataset additions (free, high value).** Add to `EvalQuestion` (`evaluation/dataset.py:23`), its loader (`load_dataset`, `:57`) and `validate_dataset` (`:74`). The dataset lives at `evaluation/datasets/kessel_point.json` and currently holds 12 questions with fields `question`, `query_type`, `expected_answer`, `answer_spans`, `notes`:
   - **`progress_variants`**: `[{until_chapter, until_time_seconds, expect: "answerable" | "no_content"}]`, two per question (just before and just after the answer span). 12 questions → ~36 cases, and **the spoiler filter is measured for the first time.**
   - **`must_include`**: labelled key facts per question, e.g. `["nine", "twenty-three"]`, `["Marianne"]`, `["thirty-one"]`. Gives the project its **first answer-quality signal**. `expected_answer` is currently loaded (`:26`, `:63`) and read by nothing. Document in the docstring that this is key-fact recall, not faithfulness, and is gameable by verbosity — which is why `citation_coverage` is reported beside it.
   - Split `unanswerable` bookkeeping into `unanswerable_labelling` vs `no_content_expected`, or `validate_dataset`'s purpose quietly stops working once the graph is in the loop.

9. **Fix the stale comment** in the `route_on_context` docstring (`query_graph.py:45-47`) and in the docstring of **`test_exhausted_budget_degrades_rather_than_looping`** (`tests/test_graphs/test_query_graph.py:63-64`) (V18). The budget-first router design is still right, but the reason is unbounded wall clock, not a superstep crash. *Identify the second one by test name:* an earlier draft cited `:58-61`, which is `test_too_few_chunks_triggers_a_requery_while_budget_remains` and carries no comment at all — the only two lines in the repo mentioning `recursion_limit` are `query_graph.py:46` and `test_query_graph.py:64`, so `grep -rn "recursion_limit"` finds both and is the reliable way in.

**Gate:** both RED tests fail for the right reason; all characterization and spoiler-leak tests green on current `main` behaviour; `validate_dataset` clean with the new fields; 392 + new tests otherwise green.

---

### Phase 0.5 — Generic audio content (no new dependencies)

**Goal:** stop being an audiobook system. Audiobooks, podcasts, talks and lecture series are all spoken-word audio with ordered parts and listener progress; only the vocabulary and one filtering assumption are book-specific.

Numbered 0.5 rather than renumbering Phases 1–9, because this document cross-references phase numbers throughout and §10 ranks them.

**Why after Phase 0 and not before:** Phase 0's characterization goldens and spoiler-leak grid are the safety net that turns the largest mechanical change in the project into a **provable pure refactor**. Done in this order, the goldens must come out byte-identical, which is the strongest gate available (§7). Done first, the biggest rename in the repo runs with nothing underneath it.

#### 1. Vocabulary: generalise the container, keep `chapter`

`book` → `content` (444 references across 32 files). **`chapter` stays** — ID3 chapter frames and Podcasting 2.0 chapters are real standards, so a podcast having chapters is correct rather than book residue.

| Today | After |
|---|---|
| `book_id` | `content_id` |
| `BookIndex`, `BookPart`, `BookRecord` | `ContentIndex`, `ContentPart`, `ContentRecord` |
| `assemble_book` | `assemble_content` |
| `books` table, `GET /books` | `content` table, `GET /content` |
| `chapter_id`, `until_chapter`, `chapter_count` | **unchanged** (344 references stay put) |
| `[chN M:SS]` citation marker | **unchanged** |

The marker not moving is the whole point. Phase 0's highest-leverage golden is the exact `assembled_context` string, the marker appears in the prompt (`generate.py:11`), the `CITATION` regex (`self_check.py:13`) and the context header (`context_assembly.py:17`) — so leaving it alone means the model sees an identical prompt and no measured number can drift. Renaming it is a separate, deliberate decision with its own rebaseline; do not fold it in here.

#### 2. Content types and progress modes

Two new fields on the content record. `content_type` is descriptive; **`progress_mode` is operative — it alone decides filtering.**

```
content_type:  "audiobook" | "podcast" | "talk" | "lecture_series" | "other"
progress_mode: "linear" | "episodic" | "none"
```

| Mode | Timeline | Permitted set | Selector | Fits |
|---|---|---|---|---|
| `linear` | Cumulative, content-absolute (today's behaviour, unchanged) | Prefix `0..cutoff` | `IDSelectorRange` | Audiobook, lecture series |
| `episodic` | **Per-chapter, each starting at 0** | Union of per-chapter prefixes | `IDSelectorOr` of ranges (V29) | Podcast series |
| `none` | Single 0-based timeline | Everything | No selector | A standalone talk — nothing to spoil |

#### 3. The invariant that actually blocks this

This is the engineering; the rename is typing. **Episodic content raises on today's code**, by design:

- `assemble_book` (`chapter_detect.py:60-72`) shifts every file after the first by the cumulative duration before it, producing content-absolute time.
- `assert_retrieval_order` (`faiss_service.py:109`) is explicit: *"start_time is checked **globally**, not per chapter"* and *"A new chapter must start strictly later than the previous chunk."*
- `permitted_cutoff` (`:49-55`) collapses progress to one integer via `bisect_right` over the **whole** index, which is only meaningful if time increases globally.

A podcast's episode 2 restarts at 0:00, so global monotonicity fails and the build asserts. Three coordinated changes:

1. **`assemble_content` applies cumulative offsets only under `linear`.** Under `episodic` each chapter keeps its own 0-based timeline. This is not merely permitted — it is *required* by the frontend, where `[ch5 14:32]` must seek to 14:32 **into episode 5's file**, not into a notional concatenated show.
2. **`assert_retrieval_order` becomes mode-aware.** `linear` keeps today's global rule **verbatim**. `episodic` requires `chapter_id` non-decreasing globally and `start_time` non-decreasing **within** each chapter. Both keys still increase lexicographically, so chunks stay sorted and **each chapter still occupies a contiguous range** — which is exactly what makes the union selector expressible.
3. **`ContentIndex.permitted_cutoff()` → `permitted_selector()`.** `linear` returns today's single `IDSelectorRange`; `episodic` bisects within each permitted chapter's contiguous range and ORs them (V29); `none` returns no selector. **Enforcement stays inside `ContentIndex`, computed from raw bounds** — §4.1(b) and Phase 7's layer 3 are preserved exactly.

   **The single integer does not disappear, and this is the part that will bite you.** `permitted_cutoff` is two different things sharing one name: a *selector input* consumed inside `ContentIndex.search` (`faiss_service.py:67`), and a *state key* written by `spoiler_filter` (`spoiler_filter.py:25`) that three things outside retrieval read as a **count**. Replacing it wholesale with a selector breaks all three, and two of them fail silently:

   | Consumer | Reads it as | What breaks if it becomes a selector |
   |---|---|---|
   | `AskResponse.chunks_visible` (`routes.py:391`) | `int` | A public API field. Pydantic rejects a selector outright — loud, at least |
   | `route_on_context` (`query_graph.py:61`) | `int` | `exhausted_corpus = permitted > 0 and retrieved >= permitted`, the requery-skip. Degrades to "always requery", burning two extra LLM calls and two searches per question — **silent, and it costs money** |
   | `spoiler_postcondition` (Phase 0 step 4) | `int` | The hard gate for Phase 7. Under `episodic` a prefix comparison is *permissive*, admitting earlier episodes the listener never played — **silent, and it is the spoiler leak the node exists to catch** |

   Plus **18 references across the suite — 14 of them assertions** — in `tests/test_services/test_faiss_service.py` (9), `tests/test_graphs/test_query_graph.py` (6) and `tests/test_nodes/test_retrieval.py` (3). Three of those are not assertions but *inputs*: `test_query_graph.py:275,285,295` hand `route_on_context` a literal `"permitted_cutoff": 1 / 0 / 40`, which is the second row of the table above stated as a test. If the key stops being an integer those three stop testing anything meaningful while still passing.

   **So make the split explicit rather than renaming one thing into another:**
   - **`ContentIndex.permitted_selector(...)`** — the faiss object. **Never enters state.** It is not checkpoint-serialisable and would violate the plain-dicts rule at `faiss_search.py:14-18` (V23). It is constructed and consumed entirely inside `search`.
   - **`ContentIndex.permitted_count(...)`** — the integer, still `bisect_right`-derived under `linear` (identical value to today) and the **sum of the permitted ranges' sizes** under `episodic`. This is what `spoiler_filter` writes to state. **Keep the state key named `permitted_cutoff`** so all 18 existing references, `AskResponse.chunks_visible` and the `route_on_context` requery-skip are untouched by this phase, and note in its docstring that "cutoff" is now a count rather than a prefix bound. Renaming the state key is a separate, deliberate commit with its own rebaseline — do not fold it in here, for exactly the reason the `[chN M:SS]` marker is not being renamed either.
   - **`ContentIndex.permits(position, until_chapter, until_time_seconds) -> bool`** — the membership predicate Phase 0 step 4 calls. Under `linear` it is `position < permitted_count(...)`; under `episodic` it tests membership of the permitted range union; under `none` it is always `True`.

   Three methods, one shared derivation of the permitted region, no caller passing policy. `chunks_visible` keeps meaning "how many chunks this listener may see", which stays true and useful in every mode.

**Persist `progress_mode` in the FAISS sidecar `metadata.json`, not as a search argument.** The timeline convention is baked into the stored `start_time` values, so it is a property of the built index. A caller cannot supply it, and layer 3 stays pure: no caller passes policy, just as no caller passes a cutoff.

**A hazard that disappears, and one that does not.** Phase 8 warns that dropping chapter 11 from a partial ingestion shifts chapter 12's absolute times ~1 hour earlier, silently over-including content — nothing raises, because both keys still increase. **Under `episodic` that cannot happen**, since timelines are not cumulative and a missing episode shifts nothing. Under `linear` it remains exactly as dangerous. Record both; the difference is a real argument for classifying podcast content correctly.

#### 4. Migrating existing data

Four items are already indexed. **Non-negotiable: the migration must not change any existing item's filtering behaviour.**

- SQLite: `books` → `content`, add `content_type` and `progress_mode`, rebuild the `chunks_by_chapter` index on the renamed column (`metadata_service.py:13-37`). **Every existing row defaults to `audiobook` / `linear`**, reproducing today's behaviour byte-for-byte — including `doac-quits` and `doac-quitz`, which are podcasts and stay `linear` until deliberately reclassified.
- **Reclassifying requires a re-ingest**, because the stored timeline convention differs. Say so in the API and the README; a mode flip on an existing index would reinterpret every `start_time` it holds.
- FAISS sidecars: `progress_mode` defaults to `linear` when the key is absent, so existing `metadata.json` files load unchanged.
- Disk directories are opaque slug ids and need no migration.

#### 5. Reach

- **API:** `content_id` replaces `book_id` in `app/api/models.py`; `GET /content` replaces `GET /books`. Keep `/books` as a deprecated alias for one release — `frontend/` uses it and so may saved client state.
  **The path alias is not sufficient on its own: `book_id` is also a request *field*.** `AskRequest.book_id` (`models.py:63`) is posted in the JSON body by `frontend/api.py:85` and `:107`, and `IndexStats.book_id` (`:110`) is returned in a response body. The in-repo frontend is updated in the same commit, so it is not the risk; any client outside this repo posting `{"query": ..., "book_id": ...}` to `/qa/ask` is. Give the renamed field a validation alias (`content_id: str = Field(min_length=1, validation_alias=AliasChoices("content_id", "book_id"))`) for the same one-release window as the path alias, and add one test posting the legacy body shape. If you would rather take the break, that is a defensible call — but make it explicitly and say so in the README, rather than shipping a path alias that implies a compatibility promise the body shape does not honour.
  **`AskResponse` is unaffected** — it carries no `book_id` (`models.py:87-101`), which is precisely why the Phase 0 goldens can come out byte-identical. See the gate below.
- **Chapter detection:** `detect_chapters` (`chapter_detect.py:34`) infers from filenames and falls back to position order. For a podcast one file is one episode, so the existing fallback is already correct. Richer sources (ID3 chapter frames, RSS feeds) are **future work, not this phase**.
- **Eval:** `progress_variants` gains a mode dimension. **Be honest that `episodic` ships unmeasured otherwise** — `evaluation/datasets/kessel_point.json` is an audiobook. §7 notes the fixture is a JSON segment list needing no audio and no Whisper run, so add a small episodic fixture here rather than deferring it.
- **Docs:** `README.md` and `VOXSEARCH_SPEC.md` describe an audiobook system throughout.

**Gate:** all Phase 0 goldens **byte-identical** after the rename — this is the entire reason for the ordering, and any drift means the rename was not pure. **This gate is achievable, and it is worth knowing why before you start:** `AskResponse` contains no `book_id`, and the `[chN M:SS]` marker is deliberately not being renamed, so both the full-`AskResponse` golden and the highest-leverage `assembled_context` string golden are untouched by the rename. Only the *request* bodies the goldens' `TestClient` calls send change. If an `AskResponse` golden does drift, the rename leaked into the response surface and is not pure.

Also gate: spoiler-leak grid green under `linear` and re-run under `episodic`; migrated content returns **identical `(position, score)` lists** to pre-migration; `assert_retrieval_order` still rejects a global-monotonicity violation under `linear` and accepts per-chapter timelines under `episodic`; a `none`-mode item applies no filter; `IDSelectorOr` verified present in the built selector for a multi-range case.

Plus three gates on the cutoff split above, all cheap and all guarding a silent failure:
- **`permitted_count` returns the identical integer to today's `permitted_cutoff`** for every one of the 13 existing assertions, and `chunks_visible` is unchanged in the `AskResponse` goldens.
- **`route_on_context`'s requery-skip still fires** — pin `exhausted_corpus` on a case where retrieval already returned everything permitted, under both modes. A silent regression here shows up only as a doubled LLM bill.
- **`spoiler_postcondition` actually rejects an `episodic` leak.** Hand it a chunk from a permitted chapter's *later* episode-relative position and one from an unplayed earlier episode, and assert `SpoilerLeak` on the second. A prefix comparison passes this test wrongly, which is the whole point of writing it.

**Rollback:** the rename is mechanical and revertable as one commit. The DB migration needs a down-migration written before the up-migration runs.

---

### Phase 1 — Async streaming + defect #1 (no new dependencies)

**Goal:** fix the reducer bug and delete the hand-rolled concurrency. Highest value per unit of risk in the plan.

**File:** `app/api/routes.py:401-471`.

**Steps:**

1. `def ask_stream` → `async def ask_stream`; the body becomes a plain `async def body()` generator (`StreamingResponse` accepts it directly).
2. `services.graph.stream(state, stream_mode="updates")` → `services.graph.astream(state, stream_mode=["updates", "values"])`, which yields `(mode, payload)` tuples.
3. **The fix:** delete `final.update(payload or {})` (`:444`). Keep the **last `values` payload** as `final`. `values` mode emits fully-reduced state after each superstep, so `errors` and `requery_history` accumulate correctly and the two endpoints finally agree.
4. Delete the `threading` and `queue` imports, the `run()` closure, `threading.Thread(...).start()` (`:455`), `tracing.current_run_tree()` (`:427`) and `tracing.continued_from(parent_run)` (`:436`).
5. Delete `current_run_tree` (`tracing.py:276`) and `continued_from` (`:294`) — ~40 lines that exist **only** for the thread hop, as their own docstrings state.
6. **Keep `streaming_to()` this phase** (V7). ContextVars propagate into LangGraph's executor threads, so the sink still reaches the sync `generate` node. `stream_mode="messages"` does nothing yet (no chat model), so switching now would silently stop the token stream.
7. Leave `/qa/ask` sync — Starlette's threadpool is correct for a blocking CPU-bound pipeline, and the comment at `routes.py:333-337` explaining this stays valid.
8. Add a `threading.Lock` around the lazy compile at `deps.py:83`.
9. **Keep nodes sync** (V5).

**Gate:** 392 green plus both Phase 0 RED tests now pass; `/qa/ask` and `/qa/ask/stream` return identical `warnings` for a query where two nodes append; all Phase 0 goldens unchanged.

**Rollback:** single-file revert.

---

### Phase 2 — `ChatOpenAI`, and delete the Ollama path

**Goal:** replace the hand-rolled OpenAI client with `ChatOpenAI`, **delete the Ollama path entirely**, fix defect #2, and stop maintaining two providers' worth of infrastructure for one provider.

**Dependencies:**
```
langchain-core==1.5.3      # promote transitive → explicit; your own stated rule at requirements.txt:5-6
langchain-openai           # the sole provider package; pin after checking resolver churn
                           # against openai==2.53.0 and the pydantic pins
```
**Removed:** `ollama==0.6.2` leaves `requirements.txt` along with its "Both providers are retained" comment. **Do not install `langchain-ollama` or `langchain-anthropic`.** **Do not install the `langchain` meta-package** — its only draw is `create_agent`/`init_chat_model`, and with one provider there is nothing to switch between (V20).

**Steps:**

1. **Delete the Ollama path.** It is config-gated and unreachable at the default settings, and keeping it means every subsequent phase pays to maintain two code paths for one provider:
   - `OllamaLLM` (`llm_service.py:147-326`, ~180 lines) and its 7 test functions in `tests/test_services/test_llm_service.py`
   - `parse_keep_alive` (`:31`) and `llm_keep_alive` — *"Meaningless for a hosted API, which holds nothing for us"* (`config.py:147`)
   - the `available()` TTL cache and `llm_availability_ttl_seconds` — *"The OpenAI provider answers availability from key presence and needs no cache"* (`config.py:151`)
   - `warm()` (`:199`) — there is no hosted model to pre-load
   - `llm_model = "llama3"` (`config.py:131`), the `"ollama"` literal in `llm_provider` (`:98` → `Literal["openai","none"]`), and `llm_model_in_use`'s ollama branch (`:227-228`)
   - the commented-out `ollama` service and volume in `docker-compose.yaml`, `.env.example:62-65`, and the Ollama logic in `scripts/` (86 references — the largest single concentration)

   `evaluation/` and `frontend/` contain **zero** Ollama references, so the blast radius is `app/`, `tests/`, `scripts/` and config files. **Note that §8's old claim — "271 → ~85 lines, keep `parse_keep_alive`, `available()`, `warm()`" — is wrong twice over:** the file is 679 lines, and three of those four are being deleted. Re-derive the target rather than trusting it.

2. **Run the two outstanding ablations and record the results** (§4.2 — these were never run on the current model, and both flags are currently `True` without evidence):
   ```
   python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank
   python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis
   ```
   Both were measured as harmful-or-neutral on llama3 8B and flipped on for `gpt-4o` in anticipation. They may or may not pay. Whatever happens, write it down — this is a finding, not a chore, and right now it is an open question the config comments admit to.
3. **Instantiate `ChatOpenAI` directly.** No provider factory: with one provider it is indirection with no branch. Keep `llm_provider` only to select `"openai"` vs `"none"` (the degraded path). Preserve the `enable_tracing`-style discipline in the README — transcript excerpts leave the machine on every question, and that is now the default rather than an opt-in.
4. **Build three model configurations:** `answer_model` (temperature 0.0), `audit_model` (0.0, used via structured output), `audit_resample` (temperature ≈0.3, the fallback). **Honour `openai_send_temperature`** (`config.py:123`) — newer models reject an explicit temperature and accept only their default, which the current client already handles by detecting the rejection.
5. **Replace `structured()` behind the Phase 0 seam** with `with_structured_output(schema, method="json_schema", include_raw=True)`.
   **Pass `method` explicitly.** The default may be tool-calling, which on OpenAI is a *different and non-strict* mechanism — a behaviour change disguised as a refactor. `method="json_schema"` is the same mechanism as the current `response_format={"type":"json_schema", …, "strict": true}` (`:506-513`).
   **Verify what `langchain-openai` does with `strict_json_schema`'s job.** `strict_json_schema` / `_strictify` (`:63-116`) rewrites a Pydantic schema into the subset strict mode accepts, stripping 13 keys (`default`, `minLength`, `pattern`, `minimum`, `minItems`, …) and forcing `additionalProperties: false` with every property required. If `with_structured_output` does not perform an equivalent rewrite, schemas carrying field constraints will fail outright or silently degrade. Establish which, and pin it with a golden — this is the single most likely source of a Phase 2 regression.
6. **Fix defect #2 with `with_fallbacks`, not `with_retry`** (V9):
   ```
   audit_model.with_structured_output(S, include_raw=True)
       .with_fallbacks([audit_resample.with_structured_output(S, include_raw=True)])
   ```
   Attempt 2 is now a genuinely different sample. Use `include_raw=True` for parse/validation failure and a trailing `.with_fallbacks([RunnableLambda(lambda _: None)])` for transport failure; `structured_or_none` returns `parsed or None`. ~15 lines replacing 38.
7. **`NullLLM` → `UnavailableChatModel(BaseChatModel)`** (~25 lines): `_generate` returns `AIMessage(content="")`; override `with_structured_output` to return `RunnableLambda(lambda _: None)`. This keeps `generate.py:66-72` and `query_analysis.py:160` **completely untouched**, so ~14 degraded-path tests stay green with no edits.
   The degrade-don't-crash property is unchanged; only its trigger moves. Availability is now **key presence** rather than a reachability probe, so `UnavailableChatModel` is what you get with no `OPENAI_API_KEY`. **Boot must still succeed without a key** — a missing key is a degraded service, not a failed start.
8. **Keep `get_llm()`** (`:644`) as the single construction seam. Everything else the original draft listed here — `parse_keep_alive`, the `available()` TTL cache, `warm()` — is deleted in step 1; see the note there.
9. **Delete from `app/services/tracing.py`:** `LLMCall` (`:136`), `_usage` (`:176`), `_timings` (`:219`), `llm_span` (`:235`) — ~105 lines that exist only because the client is not a Runnable. langchain-core traces `BaseChatModel` calls as `run_type="llm"` natively with `usage_metadata` populated.
   **`_timings` goes too, and the original reason for keeping it no longer applies.** That reason was Ollama's nanosecond `prompt_eval_duration` / `eval_duration`, whose prefill/decode split told you where a slow answer went. OpenAI reports token usage and no such split, so there is nothing to preserve. The replacement concern is **tokens and cost per call**, which langchain-core populates as `usage_metadata` for free. Do not revive the span machinery to hold it.
10. **Keep in `tracing.py`:** `configure()` (`:32`), `is_enabled()` (`:79`), `flush()` (`:91`, still needed for langsmith-sdk#457), `span()` (`:113`, still wrapping the 5 ingestion stages). The env-var popping at `:28,42,61` matters **more** after migration, not less: LangChain builds run trees on every invoke, so a stray `LANGSMITH_TRACING` now leaks every node and every prompt rather than a handful of explicit spans.
11. **Migrate the test double.** `ScriptedLLM` (`tests/conftest.py:79`) → `RecordingFakeChat(BaseChatModel)` (V11 — LangChain fakes cannot do structured output):
    - `_generate` → `ChatResult`, recording rendered messages
    - `_stream` → **must** yield `ChatGenerationChunk(message=AIMessageChunk(...))`; an `AIMessage` fails pydantic validation. Call `run_manager.on_llm_new_token`
    - override `with_structured_output`, keeping `schema.__name__` dispatch so one instance serves all four schemas in one graph run
    - expose back-compat `prompts` / `systems` properties derived from recorded calls, so ~30 existing assertions keep passing. Retire them in a later, separate commit
    - **keep `label_every_excerpt` (`:121`)** regex-scraping the rendered human message. Its sensitivity to prompt format is a *feature* — it is the only thing that will notice if templating renumbers the excerpt list
12. **Strengthen the autouse network guard.** It is `never_call_anyone_from_the_test_suite` (`tests/conftest.py:16`) — **not** `never_trace_the_test_suite`, which does not exist and which an earlier draft of this document named. Also pop `LANGSMITH_API_KEY` and assert `langsmith.utils.tracing_is_enabled() is False`. Add a test that a full graph invoke with `enable_tracing=False` constructs no `langsmith.Client` (monkeypatch it to raise). With a hosted provider this fixture now guards **spend** as well as privacy: an escaped real client in a test run bills real money.
13. **Add one opt-in contract test** `@pytest.mark.requires_openai`, deselected by default: a structured call returns an instance, and a deliberately unsatisfiable schema returns `None` rather than raising. This is the honest answer to fake drift — but unlike the local-Ollama version it originally described, it needs a real key and bills per call, so pin it to `gpt-4o-mini` and keep it to a handful of calls.

**Rewrite:** `tests/test_services/test_llm_service.py` holds 7 test functions (11 collected, one is parametrized) against `OllamaLLM` internals — keep-alive encoding and the streaming sink. **All of them die with the class**; delete the file rather than porting it. `tests/test_services/test_openai_llm.py` is the surviving provider test file and grows the request-shape goldens. In `tests/test_services/test_tracing.py`, the ~10 covering `configure`/`is_enabled`/`flush` survive; those importing `OllamaLLM`/`streaming_to` need repointing.

**Gate:** all Phase 0 goldens **byte-identical**; the stubbed request shape still carries `response_format` with `"strict": true`, the same `strict_json_schema()` rewrite, the same judging model, and the same `openai_send_temperature` behaviour — **not** the Ollama `format=`/`num_ctx`/`keep_alive` shape an earlier draft pinned, which would have passed while an OpenAI regression went through; `structured_or_none` retry tests unchanged, including the three no-retry guards from Phase 0 step 3; **retrieval metrics exactly equal** — at default settings retrieval never touches the LLM, so any delta is a bug, which makes this the strongest and cheapest gate available; `grep -rin "ollama\|llama" app/ tests/ scripts/` returns nothing; the opt-in real-model test passes.

**Rollback:** `get_llm()` is the single seam. The deleted Ollama path stays recoverable from git history; do not keep it on a branch "for one release" — that was written when it was a live fallback, and it no longer is.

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
6. Delete `_token_sink` (`llm_service.py:28`), `streaming_to` (`:118`), and the fake's sink code (`conftest.py:102-104`).

**Gate:** SSE goldens green plus four new pins — (a) no token event carries text from a non-`generate` model call, (b) exactly one `start` per generate attempt on a forced regeneration, (c) no empty token events, (d) the error path emits `error` then terminates. **Plus:** two simultaneous streams do not interleave tokens. The old thread+ContextVar design was thread-safe by construction; the new one must be request-safe by design. First-token latency not worse.

---

### Phase 4 — `Embeddings` + `BaseRetriever` wrappers

**Goal:** make retrieval composable and traceable while keeping `IndexFlatIP` + `IDSelectorRange`. This is also the foundation for Phase 7's tools.

**New file:** `app/services/langchain_adapters.py`.

**Steps:**

1. **`VoxEmbeddings(Embeddings)`** (~25 lines) delegating to `Embedder.encode`: `embed_documents(texts)` → `.tolist()`, `embed_query(text)` → `[0].tolist()`.
   `Embedder` **stays** the implementation — `.tokenizer` (`embed.py:45-49`, borrowed by both the chunker and `count_tokens` at `query_graph.py:129`), `.dimension`, `.max_input_tokens` and `assert_within_input_limit()` (the 254→255 guard) have no `Embeddings` equivalent. And `Embeddings` returns `list[list[float]]`, forcing a numpy round-trip, so **`ingestion.py:94` keeps calling `encode_chunks()` directly.** The wrapper exists for the retriever/query side only.
   *Honest note: this buys nothing functional on its own. Do it because the retriever needs it.*
2. **`ContentRetriever(BaseRetriever)`** (~45 lines; `BookRetriever` before Phase 0.5 renamed it). `_get_relevant_documents(query, *, run_manager, until_chapter=0, until_time_seconds=0.0)` calls `ContentIndex.search` **unchanged**, then maps `SearchHit → Document(page_content=chunk.text, metadata={chapter_id, start_time, end_time, chunk_index, token_count, score, position})`.
   **How the cutoff arrives:** declared per-call kwargs. Verified to work because declaring the params sets `_expects_other_args` in `__init_subclass__` — **but they are silently dropped when the retriever is embedded in a chain.** That is acceptable here because the call site (`faiss_search`) is direct, and it keeps `ContentIndex.search`'s signature the single source of truth. Add a comment noting core's own "V1 retriever broke the interface" caveat and the removal risk. Documented fallback if that ever bites: `configurable_fields()`, which survives chains by reading `config["configurable"]`.
   **Note the failure mode this shares with Phase 7:** a silently-dropped kwarg here means the retriever searches with *no* cutoff. Passing the raw bounds rather than a computed cutoff is what keeps that a retrieval-breadth bug instead of a spoiler leak — `permitted_selector` still runs inside `ContentIndex.search` either way. Do not "simplify" by passing a precomputed selector.
   **Content identity** comes from a `Services.retriever_for(content_id)` factory mirroring `index_for`'s LRU (`deps.py:87-115`). One content item per retriever, progress per call.
3. Rewrite the `faiss_search` node body to `retriever.invoke(search_query, until_chapter=..., until_time_seconds=...)` plus a `doc_to_dict` mirroring the existing `hit_to_dict` (`faiss_search.py:35`). **State keeps plain dicts** — the checkpoint-serialisability rule at `faiss_search.py:14-18` survives verbatim.

**Gate:** **bit-identical vectors** (`np.array_equal` old vs new over the 41-segment fixture); FAISS scores equal to 1e-6; identical `(position, score)` lists for all 12 questions × the full spoiler grid, in every `progress_mode`; the in-scan selector still built inside `ContentIndex.search` (`faiss_service.py:73` for the `linear` range); spoiler-leak grid green. Watch for a wrapper adding `normalize_embeddings` or a query-instruction prefix, and for distance-vs-similarity sign conventions — `IndexFlatIP` scores are unnormalised inner products. **No acceptable delta:** a change here invalidates every index on disk.

---

### Phase 5 — Prompts as `ChatPromptTemplate`

**Goal:** prompts become inspectable, partial-able objects rendered as their own LangSmith runs.

**Four sites:** `generate.py:29` (`build_prompt`), `self_check.py:25` (`SYSTEM_PROMPT` + body), `relevance_score.py:78` (`build_prompt`), `query_analysis.py:112` (`LLM_SYSTEM_PROMPT`).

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
2. **A separate database:** add `checkpoint_path: Path = PROJECT_ROOT / "data" / "conversations.db"` to `Settings`. **Not `settings.database_path`** — `MetadataStore.connect()` (`metadata_service.py:74-88`) opens short-lived connections with `timeout=30.0` and **no WAL**, so a long-lived checkpointer write transaction would make ingestion writes block 30s and then fail. Different lifecycle (prunable), different access pattern, no forced WAL migration on the source-of-truth DB.
3. **`thread_id = f"{content_id}:{session_id}"`** — namespace by content item, because a conversation is scoped to one recording and the same session asking about a second must not inherit the first one's history. `session_id` already exists at `models.py:68`, `states.py:25` and `routes.py:365`.
4. **One new state key** in `app/graphs/states.py`: `messages: Annotated[list[AnyMessage], add_messages]`. It does **not** replace `query`/`answer` — those are this-turn scalars read by ~300 tests and both API models, while `messages` is append-only history. Wire in 3 lines: append `HumanMessage(query)` at turn start, `AIMessage(answer)` on accept / in `disclaim` / in `no_content`. **Cap it** with `trim_messages` or last-N-turns or checkpointed state grows without bound.
5. **Turn-scope discipline — the subtlest part of this plan** (V3, V4). In `states.py`:
   - `TURN_SCOPED: tuple[str, ...]` and `CONVERSATION_SCOPED: tuple[str, ...]`
   - `new_turn_state()` explicitly resets every turn-scoped key, wrapping the two reducer keys (`errors`, `requery_history`) in `langgraph.types.Overwrite([])`
   - **A test asserting `set(get_type_hints(QueryState)) == set(TURN_SCOPED) | set(CONVERSATION_SCOPED)`**, so a newly added state key *cannot* be added without classifying it. Same discipline as `assert_retrieval_order` (`faiss_service.py:109`) and the behavioural reducer test `test_errors_actually_accumulate_across_nodes` (`test_query_graph.py:25`) — make the invariant fail loudly at test time rather than silently at runtime
   - A test running two turns on one `thread_id` asserting turn 2's `warnings` do not contain turn 1's
6. **`contextualise_query` node** between `START` and `analyse_query`, resolving "what happened to him?":
   - **Deterministic pre-filter first.** Only call the model when history is non-empty *and* the query looks anaphoric (standalone/leading pronouns with no proper noun present, or query < 5 tokens). Rewriting a query that needs no rewriting is how you break a working retrieval path — and `query_analysis.py:88` already establishes that regexes earn their place here
   - **Structured rewrite with `reason` declared first**: `StandaloneQuery(reason: str, standalone_query: str, referents: list[str])`. Constrained decoding emits fields in declaration order, so reasoning precedes the answer rather than rationalising it — the documented trick at `query_analysis.py:133-136`
   - **Writes `search_query`, never `query`.** Identical invariant to `requery.py:29-33`: `generate` must answer the question actually asked. `test_requery_searches_the_rewrite_but_answers_the_original_question` is the template for the new test
   - **Verify the rewrite in code, extractively.** Reject it (fall back to the original) if it introduces a proper noun appearing in neither the history nor the original query. ~10 lines, deterministic, same falsifiability pattern as `verify()` (`relevance_score.py:68`) and `check_grounding`'s verbatim-quote check. Without it, the model will invent a character name into the search query and you get confident, well-cited, wrong retrieval
   - Feed it **only the last N=2 turns** as (question, answer-first-sentence) pairs. Not the transcript, not the retrieved chunks
7. **Spoiler guard on history — a new attack surface on the headline feature.** A listener asks at chapter 9, rewinds, asks at chapter 3. Chapter-9 content now sits in `messages` and can leak back through the rewritten query or the prompt. `check_spoilers` validates *citations*, not *queries*. Two required guards, with their own test (model it on `test_spoiler_filter_flows_through_the_graph`):
   - store `until_chapter`/`until_time_seconds` **per turn** and **drop history turns whose progress exceeds the current request's**
   - draw the referent whitelist in step 6 only from permitted history
8. **Flag it:** `enable_query_contextualisation: bool = False` until measured. Add multi-turn question pairs to the eval dataset so it ships exactly as reranking did.
9. **Tripwire edits:** prepend `contextualise_query` to the visit-order lists in **`test_streaming_yields_one_update_per_node`** (`test_query_graph.py:175-186`) and **`test_empty_branch_skips_assembly_and_generation`** (`:259-266`), **in the same commit as the node**. Identify them by name — an earlier draft of this document gave line ranges that landed on two unrelated behavioural tests, which would have left both real tripwires armed and failing while two tests that assert nothing about shape were edited instead. Node-set (subset) and back-edge-count tests need no change. Make the node **always present but disabled by default**, matching the existing `score_relevance`/`self_check` wiring pattern; add an assertion that with the flag off it is a pass-through and `search_query == query` on turn 1, so the default configuration's cost stays pinned.
10. **README:** checkpoints persist questions and answers containing transcript excerpts to local disk indefinitely. This deserves the same treatment as the existing tracing paragraph, plus a retention/prune story and a default-off flag.

**Gate:** single-turn behaviour identical with no `thread_id`; turn 2's `warnings` do not contain turn 1's; a turn-2 cutoff is applied to turn 2 (a listener who rewinds is not served turn-1 context); spoiler-leak grid re-run with a `thread_id` present; message growth bounded.

---

### Phase 7 — Tool-calling retrieval

**Goal:** the production requirement — model-driven retrieval, with the spoiler guarantee provably intact.

Use **`ToolNode`** driven by the Phase 2 chat model. **Not `create_react_agent`** — its LangChain 1.x home is `langchain.agents.create_agent`, needing the extra `langchain` dependency, and a second chat-model instance risks diverging from Phase 2's tracing/streaming configuration.

**`gpt-4o` is the model, so this phase has no model prerequisite** and the original draft's premise — that an 8B model choosing control flow is the central risk — no longer applies. The remaining risks are spend and unbounded loops, both addressed below.

```
START → agent ⇄ tools → ... → spoiler_postcondition → END
```

Tools: `search_transcript(query, top_k)`, `look_up_chapter(n)`, `get_listener_progress()`.

**Define them with `@tool(response_format="content_and_artifact")`, returning `(rendered_text, [chunk_dict, …])`** where each dict carries `position` (already on every hit, `faiss_search.py:35`). V26 verifies the string reaches the model and the structured list does not; V27 that it is recoverable from final state; V28 that it survives checkpointing. This is not decoration — layer 4 and the evaluation harness both depend on it, for reasons given below.

**The spoiler cutoff must be unbypassable. Four layers, all required:**

1. **Never a tool argument.** No tool signature mentions the cutoff, so it can never appear in model-generated JSON. Use `ToolRuntime`: a parameter typed `runtime: ToolRuntime` is stripped from the schema shown to the model — V25 confirms a tool declaring `(n, runtime)` reports `args == ['n']`.
2. **In `runtime.context`, not state.** `StateGraph(QueryState, context_schema=ListenerScope)` with a **frozen** dataclass, passed as `invoke(state, context=ListenerScope(...))`. Context is run-scoped and immutable; state is writable by any node and, in a messages-carrying agent, indirectly influenced by model output. `InjectedState` would put the security boundary in a mutable channel. `InjectedStore` is wrong — the cutoff is per-request, not persisted. After Phase 0.5 `ListenerScope` also carries `progress_mode`, and for `episodic` a per-chapter map rather than a single bound.
3. **Enforcement stays in `ContentIndex.search`**, which computes `permitted_selector` **itself** from raw bounds (`faiss_service.py:57-83`). **Never add an overload accepting a caller-supplied cutoff or selector.** Note the existing pipeline already has this property: `faiss_search` passes the raw bounds through (`faiss_search.py:24-30`) and does *not* use the `permitted_cutoff` that `spoiler_filter` wrote — that value is informational. Preserve that. `look_up_chapter` must clamp to `min(n, scope.until_chapter or n)` **and return the clamped value in the tool result**, so the model cannot narrate a chapter it was not given.
4. **`spoiler_postcondition` from Phase 0** as the terminal assertion, raising rather than returning a leaked answer.
   **This layer does not work unless step 4 is extended, and the reason is easy to miss.** Phase 0 defines the check over `context_chunks`, which `context_assembly` writes — and the agent path never runs `context_assembly`. Its evidence lives in `ToolMessage`s instead. As written, layer 4 would assert over an empty list on precisely the path it exists to guard, and pass. **Extend the caller to walk `messages` for `ToolMessage.artifact` and check those dicts too** (V26–V28). Add a test that deliberately returns an out-of-range `position` from a tool and asserts `SpoilerLeak` is raised — a layer that has never been seen to fail is not known to work.

**Bound the loop — `tools_condition` will not do it for you.**

`tools_condition` routes purely on whether the last message carries `tool_calls`; it has **no budget concept**. With V18's recursion limit of 10007, an agent that keeps searching is bounded only by wall clock and spend. This is the same failure `route_on_context` was written to prevent (`query_graph.py:45-47`: *"Retry budget is checked before the chunk count so an exhausted loop always terminates"*), and the answer is the same shape:

- add `tool_calls_used: int` to state, incremented by the tool node
- replace `tools_condition` with a **budget-first router** mirroring `route_on_context` — check the budget before inspecting `tool_calls`
- add `max_tool_calls: int` to `Settings`, commented in house style
- **at budget, route to `disclaim` or `no_content`, never bare `END`.** A budget-exhausted agent must degrade the way the requery loop does, not return an answer that skipped its guards
- test it the way the requery cycle is tested, by traversal counts (`test_requery_loop_runs_and_terminates`, `test_query_graph.py:189-210`)

**Move `no_tool_call_rate` rather than only measuring it.** A model answering from parametric memory instead of searching is the failure this metric names. The deterministic mitigation, consistent with a codebase where a regex beat LLM classification: **force the first hop** with `bind_tools(..., tool_choice=...)`, so the agent cannot answer without searching at least once. `no_tool_call_rate` then measures second-and-later hops, which is the interesting number. `tool_choice` is supported on `ChatOpenAI`; with the Ollama path deleted there is no second provider to verify against.

**Measurement, following the established pattern:**

- `enable_agentic_retrieval: bool = False` in `Settings`, commented in house style
- `EvalConfig.retrieval_mode: Literal["fixed", "agent"] = "fixed"`, joining `label()` and `pair_by`'s key tuple (`sweep.py:196-206`)
- `--ablate-agentic` → `axes["retrieval_mode"] = ["fixed", "agent"]`
- `evaluate_question` takes a `retriever(question, index, scope)`. For `"agent"`, define the ranking as **the union of chunks its `search_transcript` calls returned, in first-seen order, deduped by `chunk_index`** — so hit@k / MRR / nDCG are computed on comparable objects. **Read this from `ToolMessage.artifact`, not by re-parsing the rendered tool output** — that is the second reason for `response_format="content_and_artifact"`, and it means the ranking is exact rather than recovered from a formatted string
- **Report `mean_chunks_seen` beside every score.** An agent making 3 calls sees more chunks, so recall@10 flatters it. Same discipline as reporting `random_hit_at_k` beside `hit@k`
- New agent-only metrics: `tool_call_validity_rate`, `mean_tool_calls`, and **`no_tool_call_rate`** — a model answering from parametric memory instead of searching produces a fluent, uncited, ungrounded answer about a recording it half-remembers, which is exactly what `no_content` and the citation system exist to prevent. **This number should decide whether the agent ships default-on**, and `tool_choice` forcing (above) is the lever that moves it
- **Cost is a first-class axis here.** An agent multiplies calls per question against a paid API. Report tokens and calls per query beside every quality score; a retrieval gain bought at 4× spend is a finding, not a win

**Gate:** the spoiler-leak grid must pass **through the agent path**, in every `progress_mode`, including the deliberate out-of-range-`position` test that proves layer 4 actually fires; `citation_validity == 1.00`; `no_tool_call_rate` recorded; a cost gate on model calls and tokens per query; the tool-call budget terminates the loop and routes to a degraded terminal rather than `END`. Default stays off until the ablation justifies otherwise.

---

### Phase 8 — Ingestion: transcript cache, then graph

#### Step 1 — Transcript disk cache (no graph, no dependency, ~40 lines)

**This delivers the entire user-visible resumability win at a fraction of the risk. Ship it as its own change.**

Inside `_transcribe_all` (`app/services/ingestion.py:140-204`), persist each file's transcript as it completes:

```
data/transcripts/{content_id}/{filename}.{transcript_model}.json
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

Also worth noting: `app/services/ingestion.py` has **no dedicated test file** today — its only coverage is 3 tests smuggled into `tests/test_nodes/test_transcription.py` (`:290`, `:342`, `:373`). The query graph has 27 tests because its nodes are independently callable closures. This rewrite gives the least-tested module in the app the same property.

**Required design points:**

- **`config={"max_concurrency": settings.whisper_parallel_files}`** (V17). Without it a 12-file book launches 12 concurrent decodes on the default `min(32, cpu+4)` pool, destroying the measured finding at `config.py:100-112` (four files at two threads was 1.44x faster; two files at four threads was *slower than sequential*). **Add a test asserting the cap is passed** — losing it is a silent 1.44x regression plus CPU thrash on a machine also answering questions. `whisper_num_workers` must keep matching (`config.py:112-114`) or CTranslate2 serialises the calls.
- **Per-file isolation is an in-node `try/except`** (V15), appending to a `failed_files` reducer channel.
- **Any failure → `halt_for_resume`; index nothing.** A partial ingestion is a **spoiler bug** under `linear`, and this is subtle enough to spell out: `assemble_content` (`chapter_detect.py:60-72`) offsets each part by the cumulative duration of the parts *it was given*. Drop chapter 11 and chapter 12's content-absolute times shift ~1 hour **earlier**. `assert_retrieval_order` still passes (both keys still increase), so **nothing raises** — and a listener genuinely at 10:00:00 gets a cutoff computed against a compressed timeline, which **over-includes** and surfaces content they have not heard. There is no duration probe anywhere in the repo (no ffprobe/ffmpeg/mutagen/soundfile/librosa) to repair the offset; duration comes only from a completed decode. **The user-visible feature is a Resume button, not a partial ingestion.** (If partial success is ever wanted, the only safe case is a *trailing run* of failed files, since dropping a suffix shifts nothing. Gate on `failed_chapter_ids == the last k chapter ids`. Write it down; do not build it now.)
  **Under `episodic` this hazard does not exist** — timelines are per-chapter and never cumulative, so a missing episode shifts nothing (Phase 0.5 §3). Halting is still the right default for a uniform user experience, but the *reason* is completeness rather than safety, and the halt could legitimately be relaxed for episodic content later. Do not let a reader conclude the rule is arbitrary for one mode and load-bearing for the other without saying which is which.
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

### Phase 10 — VoxSearch as an MCP server

**Goal:** the Phase 7 tools stop being internal to one app. Exposed over MCP, any client — Claude Desktop, Claude Code, another agent — can query the library. This is the difference between *the app has an agent* and *the library is a capability*.

Depends on Phase 7 (it reuses those tool definitions verbatim), independent of Phases 8 and 9.

**Direction matters.** This exposes VoxSearch *as* a server. Consuming external MCP servers as agent tools is **declined** in §5, for a reason that is not symmetric: outbound content has no transcript anchor, so no existing guard can see it.

**Dependencies:** the `mcp` SDK, not currently installed. **Everything about the mount mechanism below is unverified** — check it at execution time and pin only after confirming no resolver churn against `fastapi` and the `pydantic` pins.

**Steps:**

1. **Mount on the existing FastAPI app; do not run a separate stdio process.** `Services` (`app/api/deps.py:87-115`) holds an LRU of loaded indices. A stdio server would re-load FAISS in a second process, duplicating memory and missing that cache entirely.
2. **Expose four tools:** the three from Phase 7, plus `list_content` — an external client cannot know `content_id`s, and without discovery the server is unusable.
3. **The four layers survive with exactly one substitution.** Do not treat this as a new security design; treat it as the same one with a different cutoff source:

   | Layer | Phase 7 | Phase 10 |
   |---|---|---|
   | 1. Never a tool argument | `ToolRuntime` strips it (V25) | **Unchanged, and more important** — the client is an LLM you do not control |
   | 2. Cutoff source | `runtime.context`, frozen dataclass | No in-process graph. **The server reads listener progress from `metadata_service` for the requested `content_id`** — which is where §5 already says progress belongs |
   | 3. Enforcement | `ContentIndex.search` computes it itself | **Unchanged.** `permitted_selector`, from raw bounds. Never a caller-supplied cutoff |
   | 4. Postcondition | `spoiler_postcondition` before `END` | Same predicate, asserted on every response **before it leaves the process** |

4. **Prerequisite to confirm first:** layer 2 requires listener progress to exist in `metadata_service` as a readable table. If it does not yet, that is Phase 10's first step, not an assumption.
5. **`enable_mcp_server: bool = False`**, with a logged warning, mirroring `enable_tracing`'s discipline (`config.py:177-185`). Be accurate about what is new: `llm_provider = "openai"` already means transcript excerpts leave the machine on every question, so this is not a new *class* of exposure. It **is** a new kind of consumer — an MCP client pulls arbitrary transcript text on demand, where the answer path returns bounded, cited excerpts shaped by the pipeline.
6. **Bind to localhost by default and require a token.** Mounted on the HTTP app, the server is otherwise reachable by anything that can reach the port, and it reads a private library.
7. **`tests/test_mcp/`:** run Phase 0's spoiler-leak grid **through the MCP tool surface** in every `progress_mode`, exactly as Phase 7's gate does for the agent path. Add a **static assertion over the exposed schemas that none contains a cutoff-shaped field** — cheap, and it catches the worst available regression before it can ship.

**Gate:** spoiler-leak grid green through the MCP surface in all three progress modes; no exposed tool schema mentions a cutoff; the server is off by default; no unauthenticated path reaches transcript text.

---

## 7. Verification

### Commands

```bash
.venv/bin/python -m pytest -q                                    # 392 baseline; must stay green
.venv/bin/python -m pytest tests/test_characterization -q
.venv/bin/python -m pytest tests/test_safety -q
.venv/bin/python -m pytest tests/test_mcp -q                     # Phase 10
.venv/bin/python -m pytest -m requires_openai -q                 # opt-in; needs a key and BILLS
python -m evaluation.sweep --chunk-sizes 254 --failures
python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank      # outstanding; see §4.2
python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis    # outstanding; see §4.2
python -m evaluation.sweep --chunk-sizes 64 --ablate-agentic     # Phase 7
```

**Every command above that touches the LLM now costs money.** The suite itself does not — it runs against the recording fake and must stay that way, which is what the autouse `never_call_anyone_from_the_test_suite` fixture (`tests/conftest.py:16`) enforces.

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
| `app/services/llm_service.py` | **679 lines today.** `OllamaLLM` (`:147-326`) deleted outright; `OpenAILLM.structured` (`:498`) → `ChatOpenAI` + `with_structured_output` behind `structured_or_none`; `NullLLM` → `UnavailableChatModel`; ContextVar sink deleted in Phase 3. **Keep `get_llm()` (`:644`) and `strict_json_schema`/`_strictify` (`:63-116`) — or prove `langchain-openai` replaces the latter.** Re-derive the line target; the original draft's "271 → ~85" predates the OpenAI provider |
| `app/api/routes.py` | `ask_stream` (`:401-471`) goes async; `final.update` (`:444`) is defect #1; the thread (`:455`) and `streaming_to` (`:436`) disappear; `thread_id` lands in `graph_config` (`:352`) |
| `app/config.py` | Ollama-only settings deleted (`llm_model` `:131`, `llm_keep_alive` `:148`, `llm_availability_ttl_seconds` `:152`, the `"ollama"` literal `:98`); `content_type` / `progress_mode` / `max_tool_calls` / `enable_mcp_server` added |
| `app/graphs/states.py` | `messages` + `add_messages`; the `TURN_SCOPED`/`CONVERSATION_SCOPED` split with `Overwrite([])` that prevents cross-turn leakage; `tool_calls_used` for the Phase 7 budget |
| `app/graphs/query_graph.py` | Gains `checkpointer=None` (**must** default to None, V2), `spoiler_postcondition` (Phase 0) and `contextualise_query` (Phase 6). Stale comment at `:45-47` (V18) |
| `app/services/tracing.py` | **306 lines today**, not 248. Delete `LLMCall` (`:136`), `_usage` (`:176`), `_timings` (`:219`), `llm_span` (`:235`) and the thread-hop helpers (`:276`, `:294`). **Keep** `configure()`'s env-var discipline — it matters more after migration, not less |
| `app/services/faiss_service.py` | `ContentIndex.search` (`:57-85`) is the **single** spoiler enforcement point, via `permitted_selector` after Phase 0.5. Nothing may pass it a caller-supplied cutoff or selector. `permitted_cutoff` (`:49`) splits three ways — `permitted_selector` / `permitted_count` / `permits` — because the API, the requery router and the Phase 0 spoiler gate all read the region as a number or a predicate, not as a faiss object. `assert_retrieval_order` (`:109`) becomes mode-aware |
| `app/services/metadata_service.py` | `books` → `content` with `content_type` / `progress_mode` (`:13-37`); also the source of truth Phase 10's MCP server reads listener progress from |
| `app/services/ingestion.py` | Transcript cache in `_transcribe_all` (`:140-204`); source of every node in the new ingestion graph |
| `app/services/langchain_adapters.py` | **New.** `VoxEmbeddings` + `ContentRetriever` |
| `app/graphs/ingestion_graph.py` | **New.** Phase 8 step 2 |
| `app/mcp_server.py` | **New.** Phase 10 |
| `tests/conftest.py` | `ScriptedLLM` (`:79`) → `RecordingFakeChat`; strengthen `never_call_anyone_from_the_test_suite` (`:16`); `anyio_backend` fixture. **9 test files depend on its recording surface**, so this file gates Phases 2–3 |
| `evaluation/dataset.py` | `is_relevant` (`:38-50`) as the shared oracle; new `progress_variants` / `must_include` fields; an episodic fixture beside `datasets/kessel_point.json` |
| `app/nodes/generation/self_check.py` | `check_citations_exist` / `check_spoilers` / `citation_coverage` / `citations` / `looks_like_refusal` reused **verbatim** as evaluators |
| `evaluation/runner.py` | The hand-called-nodes path that becomes a two-mode harness |
| `scripts/`, `docker-compose.yaml`, `.env.example` | Ollama startup logic and configuration removed (86 references in `scripts/` alone) |

**Untouched by design:** `app/nodes/chunking/chunk.py`, `app/nodes/embedding/embed.py` (delegated to, never replaced), `evaluation/metrics.py`. **Already free of Ollama:** `evaluation/`, `frontend/`.

---

## 9. Learnings notes (deliverable)

This is a learning-first project: every concept gets a numbered note in `learnings/`. Existing notes run **00–15 plus 90–92, so new ones start at 16.** Write each one as the phase lands, not at the end.

**Check the directory before you create the first one — and note that `git` cannot help you here.** An earlier draft of this document said notes ran 00–14 and started new ones at 15; `learnings/15-hosted-providers.md` already exists, so `15-langchain-interfaces.md` would have collided with it. **`learnings/` is gitignored (`.gitignore:13`)**, which is why the mistake was easy to make and why it will recur: `git log`, `git ls-files` and every history-based check report the directory as empty. The only reliable check is the filesystem — `ls learnings/ | grep -E '^[0-9]' | sort | tail -1` — and it is worth re-running at the start of every phase rather than trusting this table. This document has now been wrong about it once.

**One consequence to settle with the project owner rather than assume:** §9 calls these notes a deliverable, but because the directory is gitignored they are never committed, do not appear in review, and do not survive a fresh clone. That may well be deliberate — they read as personal study notes — but "deliverable" and "untracked" are in tension, and this plan adds eight more of them. Decide which it is before Phase 0 rather than discovering it at the end.

**Read `15-hosted-providers.md` before Phase 2.** It already documents the local-`llama3`-to-OpenAI swap and, more usefully, argues that the three-method `LLM` Protocol seam is what let a whole new provider land without touching a node, a graph or a prompt. Phase 2 replaces that Protocol with `BaseChatModel`, so it is directly in tension with a note the project has already written — the new note should say what the interface change buys that the Protocol did not, rather than silently superseding it.

| Note | Covers |
|---|---|
| `16-langchain-interfaces.md` | Why interfaces beat implementations; `Embeddings` / `BaseRetriever` / `BaseChatModel`; what `IDSelectorRange` buys that a metadata post-filter cannot |
| `17-structured-output.md` | OpenAI strict structured outputs vs tool-calling vs parsing; what `strict_json_schema` has to strip and why; why `with_retry` could not fix the deterministic-resample bug and `with_fallbacks` could |
| `18-streaming.md` | ContextVar sink → `stream_mode="messages"`; why *every* model call streams and how `langgraph_node` filtering fixes it; why `values` mode fixed the reducer bug |
| `19-checkpointers-and-memory.md` | Threads, turn-scoped vs conversation-scoped state, why reducers accumulate across turns, `Overwrite` |
| `20-tools-and-agency.md` | `ToolNode`; why the spoiler cutoff lives in immutable run context and never in a tool signature; why `tools_condition` needs a budget wrapped around it; why a tool's artifact is the right channel for evidence the model must not read |
| `21-send-and-map-reduce.md` | `Send` fan-out, `max_concurrency`, why `error_handler` does not isolate branches, why a partial ingestion is a spoiler bug under `linear` and harmless under `episodic` |
| `22-generic-audio-content.md` | Why the spoiler filter was a *prefix* filter; what breaks when permission is a set rather than a prefix; how `IDSelectorOr` keeps it exact and in-scan; why timeline convention is a property of the built index |
| `23-mcp.md` | Serving tools over MCP vs consuming them; why the cutoff moves from run context to a database read and the guarantee survives; why external MCP tools are declined |

Also update: `learnings/04-langgraph.md` (checkpointers now exist; the `recursion_limit` reasoning was stale) and `README.md` (the audiobook framing throughout; new dependencies; the removal of the Ollama path; the checkpoint privacy note; that OpenAI is the default and transcript excerpts leave the machine on every question).

**The README test count is wrong in two places, and they disagree with each other:** `README.md:199` says *"305 tests, no language model required"* and `README.md:689` says *"284 tests, about eleven seconds"*. The measured baseline is **392 tests in 13.2s**. Fix both sites — and note that this number moves in almost every phase of this plan, so the honest options are to update it per phase or to stop quoting a figure that goes stale on contact. `grep -n "tests," README.md` finds both.

---

## 10. If you only do part of this

Ranked by value per unit of risk, for an agent with limited budget:

1. **Phase 0** — the safety net has value even if the migration is cancelled, and it is the only phase that finds bugs by itself. It is also the prerequisite that makes Phase 0.5 provable.
2. **Phase 1** — fixes a real user-visible bug for −25 lines with **zero new dependencies**.
3. **Phase 2 + 3 together** — deletes the Ollama path and the hand-rolled OpenAI client, and fixes a second real bug. Larger than the original draft's "~300 lines" estimate, since that predated the OpenAI provider.
4. **Phase 8 step 1** (transcript cache) — ~40 lines, no dependency, saves two hours per failed ingestion. Independent of everything else.
5. **Phase 0.5** — no new capability, but it is the phase whose cost grows fastest with delay: every phase after it writes more code in the old vocabulary. Do it early or accept a bigger rename later.

Everything after that is composability and new capability. **Phase 7 is cheaper than this document originally assumed** — `gpt-4o` is already the model, so it carries no model prerequisite and the "8B model choosing control flow" risk is gone; what remains is spend and loop termination, both of which have named mechanisms. **Phase 6 now carries the most risk.** Phase 10 is small if Phase 7 lands, and is the only phase that makes the library useful outside this app.
