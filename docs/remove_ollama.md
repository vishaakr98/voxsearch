# Remove Ollama, answer with OpenAI only

## Context

Ollama was VoxSearch's original answering backend — `llama3` 8B on Metal, chosen so the pipeline
could run with no key and nothing leaving the machine. Commit `7bdb7bc` ("Answer with OpenAI by
default, and stop starting Ollama") made OpenAI the default and stopped the scripts launching the
daemon, but kept the whole Ollama path in place as a selectable alternative.

What is left is a second implementation of every LLM concern — client, availability probe, warm-up,
keep-alive parsing, schema-constrained decoding, its own token-count and duration shapes in tracing,
and 73 references across `scripts/` — that nothing exercises. `VOXSEARCH_LLM_PROVIDER=ollama` is not
set anywhere, no test runs against it, and the daemon is not started. It is dead weight that every
future change to the answering path has to be reasoned about twice.

This removes it. `OpenAILLM` stays exactly as it is — hand-rolled, no LangChain. The `LLM` Protocol
and `NullLLM` stay, because `none` remains a real provider and is what the whole test suite runs on.

**Outcome:** one answering backend, `llm_service.py` down from 679 to ~500 lines, and a
`VOXSEARCH_LLM_PROVIDER=ollama` that fails loudly at construction instead of silently returning
retrieved passages forever.

## Non-goals

Stated explicitly because each is a plausible thing to drift into:

- **No LangChain migration.** `docs/langchain-migration-plan.md` and the
  `refactor/langchain-migration` branch are out of scope. `main` is the source of truth.
  (Consequence accepted knowingly: that committed doc still tells a future reader to keep Ollama as
  the local default. A deliberate deferral, not an oversight.)
- **Embeddings are not touched.** `sentence-transformers` / `all-MiniLM-L6-v2`
  (`app/nodes/embedding/embed.py:35`) was never Ollama. Changing it would invalidate the books in
  `faiss_store/` and force a re-embed.
- **No `pytest.ini`, no retuning of timeouts or feature flags, no `tiktoken` swap.** See Follow-ups.
- **`VOXSEARCH_SPEC.md` and `learnings/06`, `learnings/14` are frozen.** Both gitignored; the spec is
  a historical artifact and 06/14 are the record of how the Ollama path worked. Rewriting history to
  match the present makes the notes worthless.

## Decisions taken

| Decision | Choice |
|---|---|
| Provider `Literal` | Narrow to `["openai", "none"]`. A stale `ollama` value becomes a `ValidationError` at boot — loud beats degrading to passages forever. |
| `scripts/ --with-ollama` | Deleted outright, including the live `stop.sh` path. `README` points at `brew services stop ollama` for a leftover daemon. |
| `tracing.llm_span(provider=)` | Keep the parameter, **drop the default**. All three call sites already pass it; a default of `"openai"` would let a future call site silently mislabel. |
| Measurement attributions | **Keep every "measured with llama3 8B" caveat** in comments and README. Those numbers are stale; the attribution is what stops them reading as current. |
| Learnings note | Append a short section to `learnings/15-hosted-providers.md`, which already records the move to OpenAI. No new numbered note — this is the last step of that story, not a new concept. |

---

## Phase 1 — `app/`

### `app/config.py`

Delete four fields, keep four that only *look* Ollama-specific:

- Delete `llm_model`, `llm_host`, `llm_keep_alive`, `llm_availability_ttl_seconds`.
- **Keep `llm_temperature`, `llm_timeout_seconds`, `llm_context_tokens`,
  `llm_answer_reserve_tokens`.** All four sit under the `# ---- ollama` header and all four are read
  by `OpenAILLM`. A section-level delete silently breaks answering.
- Retitle the section header and drop the "Ollama only. Ignored when llm_provider is openai" line.
- `llm_provider: Literal["openai", "none"] = "openai"`.
- The `llm_context_tokens` comment ends "Ollama additionally sends it as `num_ctx`". Drop that
  clause; keep the rest, including the spend-cap paragraph.
- `llm_model_in_use` → collapse to `return self.openai_model if self.llm_provider == "openai" else
  ""`. Update the docstring: it currently cites the Ollama path's `"llama3, unavailable"` as the
  reason for reading from settings rather than the client. The reason survives (an unusable OpenAI
  provider should still name the model it *would* use); the example does not.

Note `model_config` uses `extra="ignore"`, so leftover `VOXSEARCH_LLM_MODEL` / `_HOST` /
`_KEEP_ALIVE` in anyone's `.env` are ignored silently. Only the provider **value** raises.

### `app/services/llm_service.py` (679 → ~500 lines)

Delete: `import ollama`, `parse_keep_alive`, `class OllamaLLM`, and the `get_llm()` fallthrough.
After removing the fallthrough, `get_llm()` needs an explicit terminal `return NullLLM()` — the
`if provider == "openai"` block returns on every path, but the function must still be total for the
type checker and for a provider added later.

`import ollama` is **top-level and unconditional** (unlike the lazy `import openai` inside
`OpenAILLM.__init__`). It must go in the same commit as the `requirements.txt` pin or importing `app`
breaks.

Keep untouched: `strict_json_schema`, `_strictify`, `streaming_to`, the `LLM` Protocol, all of
`OpenAILLM` including `_rejects_temperature` / `_options` / `_create` (the temperature-400 handling
is provider-independent), and `NullLLM`.

Two docstring edits: `OpenAILLM` cross-references "the same never-raise contract as OllamaLLM" —
restate the contract directly. `get_llm()`'s docstring says "never falls back between providers";
with one provider the sentence is about `none` and a missing key, so reword rather than delete.

### `app/services/tracing.py`

- **`_timings` — delete.** Ollama-only ns durations; the docstring already says so.
- **`LLMCall.record` — remove the `_timings` call.** Keep `_usage` and `_cached_tokens`. Rewrite the
  docstring, which is currently a two-provider comparison.
- **`_usage` — restructure, do not just delete the two Ollama lines.** Those lines *bind* `prompt`
  and `completion`; deleting them leaves the following `if prompt is None` reading unbound names →
  `UnboundLocalError` on every recorded call, swallowed by the blanket `except Exception` so the only
  symptom is missing metadata. Restructure to an early return:

  ```python
  usage = getattr(response, "usage", None)
  if usage is None:
      return {}
  prompt = getattr(usage, "prompt_tokens", None)
  if prompt is None:
      prompt = getattr(usage, "input_tokens", None)
  ...
  ```
  Keep the `input_tokens`/`output_tokens` fallback and its comment — that is the Responses API, not
  Ollama. `_usage(object()) == {}` must still hold; a test pins it.
- **`llm_span` — make `provider` required**, i.e. `provider: str` with no default, and drop the
  "Defaults to ollama so existing call sites stay as they are" sentence. All three callers already
  pass it.

### Comment-only edits elsewhere in `app/`

Prose that references Ollama as live context. Code unchanged in all five:

- `app/main.py` — "Ollama loads weights on first chat" and "not `settings.llm_model` — which is
  Ollama's and would report llama3".
- `app/nodes/retrieval/query_analysis.py` — "makes the graph runnable without Ollama" → without a
  provider.
- `app/nodes/transcription/transcribe.py` — "unlike Ollama, running natively buys no GPU here". The
  Metal point is about Whisper; drop the comparison.
- `app/nodes/generation/context_assembly.py` — the injected `count_tokens` estimator is justified
  entirely by "Ollama exposes no tokenize endpoint and Llama 3's tokenizer is gated on Hugging Face".
  Restate what is true now: the estimator is the MiniLM tokenizer, a proxy for OpenAI's.
  **Do not swap in `tiktoken`** — see Follow-ups.

---

## Phase 2 — `tests/`

### Delete `tests/test_services/test_llm_service.py` entirely (7 tests)

Five are already covered by `test_openai_llm.py` (streaming-matches-blocking, stream-breaks-midway,
blocking-payload). **Two are genuine coverage that must be ported**, not dropped — both test
`streaming_to`, which is kept code:

- `test_each_generation_announces_itself` — two completions must produce two `"start"` markers.
  Nothing else asserts this, and it is what stops a regenerated answer being appended to the draft it
  replaced.
- `test_the_sink_is_removed_when_the_block_ends` — leaving the block reverts to the blocking path.

Port both into `test_openai_llm.py`, reusing its existing `build` / `reply` / `delta` helpers. No new
fake and no new import: `FakeOpenAI` stores `_chunks` as a list, so each call gets a fresh iterator,
which is what makes two consecutive streamed completions work.

### `tests/test_services/test_tracing.py`

It does `from tests.test_services.test_llm_service import build` — a cross-file import of the Ollama
fixture factory. This is the one non-obvious breakage.

Resolve it by **deleting the two tests that need a client** rather than repointing the import at
another test module or hoisting `FakeOpenAI` into `conftest.py`. Both are already covered in the file
that owns the fake, and the result is that `test_tracing.py` ends up needing no provider client at
all — a better end state than rehoming the dependency.

- Delete both imports (`OllamaLLM` is already unused; only `build` was). Add
  `from types import SimpleNamespace`.
- Delete `test_instrumentation_does_not_change_what_ollama_is_sent` (asserts the Ollama wire keys
  `{"model","messages","options","keep_alive"}`) and `test_instrumentation_does_not_change_the_answer`.
- Delete `test_durations_separate_prefill_from_decode` — its subject `_timings` is gone.
- Replace `class Response` with a `SimpleNamespace` factory nesting the counts under `usage`,
  matching the OpenAI shape. Rename `test_token_counts_are_read_from_the_ollama_response` →
  `..._from_the_response`, same three assertions. **This is a net coverage gain:** that test is the
  only caller of `_usage` in the suite, so today the branch being deleted has a test and the branch
  that survives has none.
- **Keep `test_a_response_without_counts_reports_none` verbatim** — it is the only guard against the
  `_usage` `UnboundLocalError` described in Phase 1.
- `llm_span("generate", "llama3", …)` → `"gpt-4o"`. This call site becomes the sole exerciser of the
  now-required `provider` argument, so it must pass one.
- Add two small tests, because this removal makes `_cached_tokens` the surviving "extra metadata"
  function and it has zero coverage today: one on `_cached_tokens`, one on `LLMCall.record` with a
  live run (which is what catches a stale `_timings` call, since
  `test_recording_without_a_span_is_harmless` returns early and never reaches it).

### `tests/test_services/test_openai_llm.py`

- **Delete `test_ollama_is_still_selectable_and_still_probed`.** Its subject is gone and its premise
  — "the local provider is retained, not deleted" — is what we are reversing.
- **Convert that deletion into a positive guard:** parametrize
  `test_an_unknown_provider_is_rejected_at_construction` over `["gpt", "ollama"]`, so "ollama is no
  longer a provider" is an assertion rather than the absence of one. Catches someone re-adding the
  literal without a client.
- **Keep `test_a_key_alone_does_not_switch_provider`, modified.** Its intent — a stray secret cannot
  override the explicit provider decision — is fully alive. Change `llm_provider="ollama"` →
  `"none"` and strengthen `!= "OpenAILLM"` to `== "NullLLM"`. Delete the docstring hedge about a
  local server "happening to be running"; that nondeterminism was Ollama's and is now gone.
- Three docstrings: the file header (cites `test_llm_service.py` as the convention it follows — that
  file will not exist), `test_input_schema_is_not_mutated` ("including the Ollama path, which needs
  the original" — the real justification, cached shared schemas, survives and is stronger), and
  `test_blocking_calls_send_only_what_is_expected` ("Mirror of the Ollama guarantee" — this docstring
  now *owns* the instrumentation-invisibility guarantee rather than mirroring it).

### `tests/test_frontend/test_app.py` and `tests/conftest.py`

- `test_app.py` — `"llm_model": "llama3"` → `"gpt-4o"`. Cosmetic; no assertion reads the value, but
  `HEALTH` is the fixture a reader consults to learn `/health`'s shape.
- `conftest.py` — **one comment**: "Honours the token sink the way OllamaLLM does" → `OpenAILLM`. The
  claim stays true. No fixture changes: `VOXSEARCH_LLM_PROVIDER=none` remains valid, and its
  docstring needs no edit.

---

## Phase 3 — `scripts/` (73 references, ordered — two hazards)

All three entry scripts use `set -uo pipefail` **without `-e`**, and this is bash 3.2. That
combination produces two silent-failure modes and two hard-error modes, which set the order:

- An `if …; then` left with an empty body is a **syntax error that kills the whole file** — so
  `scripts/stop.sh api` breaks, not just the Ollama path.
- A `case` left with **zero arms is syntactically valid** and returns empty — so a careless
  whole-line delete in `port_of` degrades every consumer silently.
- Under `set -u`, **reading** an unset variable exits immediately; an unused declaration is harmless.
  So always delete reads of `$with_ollama` **before** its declaration.
- Without `-e`, calling a deleted function prints `command not found` to stderr and **the script
  continues and reports success** — so the `ollama_*` bodies must go after their callers.

**Hazard 1** — `lib.sh`'s `is_service` accepts `ollama`, which is the only reason `start.sh` needs a
guard in its start loop: without it, `command_of ollama` returns empty and `nohup $cmd …` runs
`nohup` with no operand. Narrowing `is_service` **first** makes the guard provably dead. The reverse
order gives a broken intermediate.

**Hazard 2** — `stop.sh` and `restart.sh` *call* `ollama_stop`. Its body must be deleted last.

These pull in opposite directions, so `lib.sh` is edited in **two passes**:

| Step | Edit |
|---|---|
| 1 | `lib.sh` `is_service` only — drop `\|ollama` from the pattern, in-line. Resolves Hazard 1. Does not break `stop.sh --with-ollama` yet: that flag appends to `$targets` *after* the positional check. |
| 2 | `stop.sh` — all sites. Removes the only live `ollama_stop` caller. |
| 3 | `restart.sh` — all sites. Removes the last caller. |
| 4 | `start.sh` — all sites. No `ollama_*` calls (both already commented). |
| 5 | `lib.sh` — everything else, including the function bodies. Resolves Hazard 2. |

### Anchors that are **not** what a grep suggests

Taking the narrower range leaves an unterminated `if`, i.e. a hard syntax error:

- `stop.sh` — the unit is the whole `if/else/fi` around the `ollama_stop` call, which collapses to a
  bare `stop_service "$svc"`. **This is the single most dangerous edit in the change.**
- `stop.sh` — the `--with-ollama` `elif` branch: delete **both** lines; dropping only the body leaves
  an empty `elif`.
- `start.sh` and `restart.sh` — the `if [ "$svc" = ollama ]` blocks include a `continue` and a
  trailing `fi`. Take all of it.
- `lib.sh` `print_status` — take the `if` and `fi` with the body.
- `lib.sh` `port_of` — the four arms are on **one physical line**. Edit *within* the line to remove
  ` ollama) echo 11434 ;;`. A whole-line delete leaves a valid, empty `case`.
- `restart.sh`'s `--all` usage line has nothing Ollama-related. Ignore it.

Re-read each site before editing rather than trusting line numbers, which shift as edits land.

### The one comment that is rewritten rather than deleted

`lib.sh`'s `probe_timeout_of` welds two justifications for the API's 20s budget:

1. *"/health reports on Ollama, which means a synchronous call out to it"* — **false now, and
   verified false in code**: `OpenAILLM.available()` returns key-presence with no request (a test
   asserts `client.calls == []`), and `/health` only reads settings.
2. *"transcription saturates the CPU for hours at a time"* — still true, and it alone carries the
   conclusion.

Keep (2) and the conclusion, drop (1). **Do not lower the timeout from 20** — losing one of two
justifications is not an argument for retuning, and silently changing a timeout while removing a
provider is how a mystery gets created a month later.

### Remaining sites

`lib.sh`: the `MANAGED` comment (the value is already correct), `probe_of`, `url_of`, the entire
`# ---- ollama` section (six functions), and the `print_status` loop.
`stop.sh`, `restart.sh`, `start.sh`: headers, usage text, the `with_ollama` declaration (**last** in
each file), the getopt arms, and the loop guards.

Deleting the `--with-ollama` arm from each getopt `case` makes the flag fall to the existing `-*)`
arm and `die` — an exit 1 with a clear message, which is the intended new behaviour.

**`start.sh`'s inline Python preflight needs no change.** It prints
`s.llm_provider if s.llm_provider != "openai" else (…)`, which is provider-agnostic; the reachable
output set just shrinks to `{ok, nokey, none}`. Both surviving `case` arms still match.

### One hole this opens — closed here

The preflight `case` has arms for `nokey)` and `none)` and **no `*)`**, while the heredoc sends stderr
to `/dev/null`. If `get_settings()` raises, `$( … )` is empty, nothing matches, and **preflight
passes silently** — the API then dies with a `ValidationError` buried in `logs/api.log` and
`start.sh` reports only "exited during startup". Narrowing the provider `Literal` is exactly what
makes that raise reachable for anyone with a stale `ollama` in their environment. Add an `ok) ;;` arm
and a `*)` that warns and names the command to run by hand.

---

## Phase 4 — dependencies and config files

- `requirements.txt` — delete `ollama==0.6.2` and rewrite the comment (currently "Both providers are
  retained. ollama is the local path; openai is the default."). Must land with the `import ollama`
  deletion. `requirements-dev.txt` needs nothing — its `httpx` is for `TestClient`.
- `.env.example` — delete the `# --- ollama only` block (`VOXSEARCH_LLM_MODEL`, `VOXSEARCH_LLM_HOST`,
  the keep-alive comment and var). Fix the provider enum. Where the prompt-budget comment says "not
  just Ollama" the clause goes but the "every provider" point stays. **Keep the "local 8B model"
  measurement attribution.**
- `.env` (gitignored) — delete the commented Ollama block and the stale enum comment. The provider is
  already `openai`; nothing active to change.
- `docker-compose.yaml` — the service is already commented out, but delete it properly: the header
  clause (keep the Whisper/Metal point, drop Ollama), the commented `ollama:` service, the
  `VOXSEARCH_LLM_HOST` line, the commented `depends_on`, and the `ollama_models` volume. `Dockerfile`
  and `.dockerignore` are already clean.

---

## Phase 5 — `README.md` (15 references)

The substantive edits, as distinct from renames:

- **Delete the no-cloud paragraph.** It claims that with `VOXSEARCH_LLM_PROVIDER=ollama` and
  `VOXSEARCH_OFFLINE_MODELS=true` "nothing leaves the machine … That path is retained and
  selectable." That guarantee is gone. Transcription and embeddings *are* still fully local, so
  replace it with the accurate narrower claim rather than deleting the privacy discussion outright.
- Delete `brew install ollama` and `ollama pull llama3` from the prerequisites. These are live
  instructions a new reader would follow.
- **The 14 contiguous lines on starting/stopping Ollama in "Running the stack", including the
  `scripts/stop.sh --with-ollama` recipe that Phase 3 deletes.** Replace with ~3 lines: the managed
  set is `api frontend mlflow`; a daemon left over from the old setup is not touched by these scripts
  and can be stopped with `brew services stop ollama`.
- The decision heading "Two providers, and the model split falls on a seam that already existed" is
  now false in its first clause but *true in its second*: `gpt-4o` / `gpt-4o-mini` still split along
  the Protocol seam. Reframe as two models rather than deleting the decision.
- "no provider falls back to another" needs softening; the surviving statement is that a broken
  provider degrades to passages and is never silently swapped.
- The "Cost and privacy of the hosted provider" heading drops "hosted"; "both providers" becomes one;
  delete the `ollama` half of the cost/privacy escape hatch.
- Renames: the Ollama stack row, the `llm_service.py` layout description, the provider enum, the
  "(This mattered more when Ollama ran locally…)" parenthetical, the containers note, and "no 4.7 GB
  download" (that was the llama3 weights).
- **Keep the measurement attributions** — "measured with a local 8B model, not yet re-measured" is
  what stops those hit@1 and MRR numbers being read as current. "Switching providers is a reason to
  re-enable it" is the one to reword, since it describes an action already taken.
- The two test counts are already inconsistent with each other and this change moves them. Recount
  and make both agree.

## Phase 6 — `learnings/15-hosted-providers.md`

Append a closing section: the seam made the deletion cheap (no node touched a provider name, so the
blast radius was one module plus config), which comments had to survive and why, and the one real
behaviour change — narrowing the `Literal` converts a stale `ollama` value from a soft degrade into a
boot failure. Leave `06-llm-generation.md` and `14-tracing.md` untouched as the historical record.

---

## Verification

Run in order; the first two catch most of Phase 3.

```bash
bash -n scripts/lib.sh scripts/start.sh scripts/stop.sh scripts/restart.sh   # each must pass
grep -rn -iE 'ollama|11434|keep_alive|num_ctx' app/ scripts/ tests/ requirements.txt \
  docker-compose.yaml .env.example                                           # must be empty
grep -rn -i 'llama' app/ README.md      # must return ONLY measurement attributions
```

Then:

```bash
.venv/bin/python -c 'from app.config import get_settings; print(get_settings().llm_model_in_use)'
.venv/bin/python -c 'from app.services.llm_service import get_llm; print(type(get_llm()).__name__)'
.venv/bin/python -m pytest tests/ -q
scripts/start.sh --status          # each of the 3 services must print a NON-EMPTY port
scripts/start.sh --help; scripts/stop.sh --help; scripts/restart.sh --help
scripts/stop.sh --with-ollama; echo "expect 1, got $?"
scripts/start.sh ollama;      echo "expect 1, got $?"
VOXSEARCH_LLM_PROVIDER=ollama .venv/bin/python -c 'from app.config import Settings; Settings()'
```

`--status` is the highest-value smoke test — it is the only command exercising `print_status` →
`pids_for` → `port_of` end to end, so it is what catches the silent empty-`case` corruption that
`bash -n` cannot see. The last command must raise `ValidationError`; that is the decision from the
table, verified rather than assumed.

End to end: `scripts/start.sh --all`, then ask a question through the frontend and confirm the answer
streams and `/health` names `gpt-4o`.

## Follow-ups deliberately not done

Each is real, each is out of scope, and leaving them unlisted is how they get lost:

1. **`docs/langchain-migration-plan.md` still says to keep Ollama** as the local default, under
   "Decisions already taken by the project owner". Excluded deliberately; it will contradict the code
   until revisited.
2. **`context_assembly.py`'s token estimator could be `tiktoken`.** With only OpenAI left the count
   can be exact instead of a MiniLM-tokenizer proxy. That changes what gets trimmed from every
   prompt, so it is a measured change, not a cleanup.
3. **`evaluation/sweep.py` gates on `llm.available()`**, which is now key-presence. A sweep with a
   *bad* key passes the gate and bills real calls before failing. Pre-existing.
4. **`enable_reranking` and `enable_llm_query_analysis` are on, on the strength of an argument rather
   than a measurement** — both were measured harmful/neutral with llama3 8B and turned back on for a
   frontier model without re-running. `evaluation.sweep --ablate-rerank` settles it.
5. **No `pytest.ini`.** Nothing registers markers or guards against a test that bills a real account.
