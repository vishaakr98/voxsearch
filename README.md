# VoxSearch

Agentic RAG engine for audio content. Give it audio files and it transcribes, indexes, and
answers natural-language questions about them, with citations back to the exact chapter and
timestamp.

Transcription, embedding and retrieval all run on your machine. Answering does not, by default —
it uses OpenAI. Three things send data off the machine:

- **The language model**, on by default. Every question sends the question itself and verbatim
  transcript excerpts to OpenAI, and every question costs money. This is the default because a
  local 8B model was measured as the weak link in two specific stages — see
  [Cost and privacy of the hosted provider](#cost-and-privacy-of-the-hosted-provider). Set
  `VOXSEARCH_LLM_PROVIDER=none` to return retrieved passages with no model at all.
- **Model loading** contacts Hugging Face to revalidate its cache. Set
  `VOXSEARCH_OFFLINE_MODELS=true` once models are cached to load from disk only.
- **Tracing**, if you turn it on. `VOXSEARCH_ENABLE_TRACING=true` sends prompts, answers and
  request metadata to LangSmith — and prompts contain transcript excerpts, so that is the
  listener's audio leaving the machine. Off by default; see [Tracing](#tracing).

Nothing leaves the machine on the ingestion path, but two things stay on it that are worth knowing
about. Decoded transcripts are cached under `data/transcripts/` indefinitely, in plain text — the
full text of every recording you have ingested, sitting beside the audio. It is derived data, so
deleting the directory costs the next ingestion a re-decode and nothing else.

And with `VOXSEARCH_ENABLE_MULTI_TURN=true`, conversations are checkpointed to
`data/conversations.db` and kept **indefinitely**. Those checkpoints hold the questions asked and
the answers given, and an answer quotes the transcript — so this is a durable, growing record of
what someone listened to and what they wanted to know about it. It is off by default. There is no
retention or pruning story yet; deleting the file is currently the whole of it.

**There is no longer a no-cloud option for answering.** The local provider has been removed
rather than retained: maintaining two providers' worth of client, availability probing and test
doubles for a path nobody ran was a cost paid on every change. Transcription, chunking, embedding
and retrieval all still run entirely on this machine — only answer generation and the judging
stages leave it. `VOXSEARCH_LLM_PROVIDER=none` gives you those local stages with retrieved
passages instead of prose, which is what the test suite and CI use. The privacy discipline is now
"the flag says what leaves", not "nothing leaves".

**Work in progress.** The pipeline works end to end: upload audio in the browser, watch it
transcribe, ask questions, and play back the passages an answer cites. The Docker setup is written
but has never been built — see [Status](#status).

## Two things that make it more than a RAG demo

**Spoiler-aware retrieval.** Answers can be restricted to the portion of the audio a
listener has actually reached. Pass `until_chapter` or `until_time_seconds` and retrieval
never surfaces content from beyond that point — useful for fiction, serialized podcasts, and
course material released on a schedule. Implemented as a prefix range over the index, so
filtering is exact and costs no measurable time.

**Components are measured, not assumed.** Every stage that costs latency has to earn it against an
evaluation harness. Two of the language-model stages were **switched off after measurement showed
they did not pay** with a local 8B model — one of them made retrieval materially worse. Both are
back on now that a frontier model answers, on the reasoning that a stronger judge is exactly what
they were waiting for, and **neither has been re-measured yet**. The command that would settle it is
in [Evaluating retrieval](#evaluating-retrieval); until it runs, treat those two as assumed rather
than earned.

## Stack

| Component | Tool | State |
|---|---|---|
| Orchestration | LangGraph (stateful graphs, conditional routing) | in use |
| LLM | OpenAI via `langchain-openai` — one model for answers, a cheaper one for judging | in use |
| LLM interface | LangChain `BaseChatModel`, strict structured output, native streaming | in use |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`, 384-dim) | in use |
| Vector search | FAISS (`IndexFlatIP`, exact) | in use |
| Transcription | Faster-Whisper (CTranslate2, int8 on CPU) | in use |
| Cross-model ASR validation | Whisper + Wav2Vec2 | deferred |
| NER | spaCy | planned |
| Metadata | SQLite | in use |
| API | FastAPI + Uvicorn | in use |
| Frontend | Streamlit | in use |
| Experiment tracking | MLflow | in use |
| Packaging | Docker Compose | **written but unbuilt** |

## Architecture

`-<>` marks a conditional edge. Every retry loop is capped at 2 attempts before proceeding with
the best available result.

### Ingestion — built

```
audio files -> detect chapters -> transcribe -> quality gate -> assemble book -> chunk -> embed -> index
```

Transcription uses Faster-Whisper. Measured on an Apple M3 against a LibriVox recording, it runs
at **5.6x realtime** sequentially — about two hours for a twelve-hour audiobook. Setting
`VOXSEARCH_WHISPER_BATCH_SIZE=8` switches to batched decoding at **14.6x**, cutting that to roughly
fifty minutes, at the cost of coarser segments (26 seconds average against 4), which means a citation
can begin playback up to half a minute before the line it refers to. Off by default, because
citation precision is a headline feature.

Note that synthetic speech transcribes about three times faster than real narration, because natural
variation triggers Whisper's fallback decoding. Benchmarks taken on text-to-speech audio are
optimistic. Chapter numbers come from filenames, all-or-nothing: if every file
yields a distinct number they are used, otherwise position order is, because a partial numbering
would silently reorder the book.

Each file's timestamps restart at zero, so assembling a book shifts every file by the cumulative
duration before it. The index asserts that timestamps advance across chapters and refuses to build
otherwise — without book-absolute time the spoiler filter would silently return forbidden
passages.

The quality gate cannot use WER or ROUGE-L as the specification proposes, because both need a
reference transcript and a user upload has none. It uses Whisper's own reported signals instead —
average log-probability, no-speech probability, and compression ratio, with the thresholds Whisper
itself publishes for detecting a failed decode — plus repeated-n-gram detection, which names the
looping phrase rather than merely flagging that something is wrong.

Repetition is judged by proximity rather than frequency. A stuck decoder repeats a phrase back to
back; epic verse, liturgy, and song choruses repeat deliberately at intervals. Counting occurrences
alone flagged the Homeric formula "tell me, and tell me true" in a recording of the Odyssey, so only
repeats landing within a few phrase-lengths of each other count.

Chunking is token-aware against the embedding model's own tokenizer, splits hard at chapter
boundaries and at silence gaps, and maps each chunk back to its source segments for timestamps.

### Ingestion — planned

Entity extraction, embedding quality gates, and cross-model transcription retry are not
implemented. See [Notable design decisions](#notable-design-decisions) for why cross-model retry is
deferred rather than dropped.

### Query — built

```
question -> classify -> spoiler filter -> FAISS search -> [score relevance] -<> assemble -> generate -> self-check -<> answer
                                                ^                  |                                        |
                                                |                  v                                        v
                                                +----------- rewrite query                          retry with feedback
                                                             (max 2)                                 (max 2, then disclaim)
```

Query classification decides type (factual / analytical / summary / specific) and scope, which
sets `top_k` — 3 for a narrow factual lookup, up to 15 for a chapter summary. Two implementations
exist: a rule-based classifier that scores 0.92 on the eval set for free, and an LLM one that is on
by default with a hosted provider. The rules remain the fallback whenever the model is unavailable
or its reply cannot be parsed, so a confused model degrades to a known-good baseline rather than to
nothing.

`[score relevance]` judges each retrieved passage and drops the weak ones. It is on with a hosted
provider and was **measured as harmful with a local 8B model** — see
[Notable design decisions](#notable-design-decisions). Its verdicts must carry a verbatim quote,
which is checked against the passage in code, so an unevidenced claim is demoted regardless of how
strong the model is.

Four of the five model stages use the cheaper judging model; only answer generation uses the
stronger one. That split needs no plumbing: `complete()` has exactly one caller and `structured()`
has the other four, so the boundary already existed.

If retrieval yields too little, the query is rewritten and searched again, up to twice. The
rewrite is stored separately from the user's question so the answer still addresses what was
actually asked. If the self-check rejects an answer, generation is retried with specific feedback,
up to twice, after which the answer is returned with a caveat rather than discarded.

## Project layout

```
app/
  config.py                       env-driven settings and thresholds
  graphs/
    states.py                     QueryState, with an accumulating errors reducer
    query_graph.py                node wiring, routers, retry caps
  nodes/
    transcription/
      transcribe.py               Faster-Whisper -> segments with confidence signals
      validate.py                 confidence and repetition quality gate
    chunking/
      chunk.py                    token-aware chunking with timestamp mapping
      chapter_detect.py           chapter numbering and book-absolute timestamps
    embedding/embed.py            batched encoding, token-budget assertion
    retrieval/
      query_analysis.py           rule-based and LLM classification
      spoiler_filter.py           listener progress -> index prefix cutoff
      faiss_search.py             query embedding and filtered search
      relevance_score.py          LLM re-ranking with quote verification
      requery.py                  query rewriting for the retry loop
    generation/
      context_assembly.py         ordering, deduplication, budget trimming
      generate.py                 answer generation with fallback
      self_check.py               citation, spoiler, coverage, grounding checks
  services/
    faiss_service.py              index build, persistence, range-filtered search
    llm_service.py                ChatOpenAI wiring, strict-schema transform, the fail-open seam
    metadata_service.py           SQLite content and chunks, plus the book->content migration
    job_service.py                background job status
    ingestion.py                  audio -> indexed book
  api/
    models.py                     request and response schemas
    routes.py                     endpoints
    deps.py                       service container, index cache
  main.py                         app factory and lifespan
evaluation/
  metrics.py                      hit@k, recall@k, MRR, nDCG, random baseline
  dataset.py                      time-anchored ground truth and validation
  runner.py                       one configuration -> one result
  sweep.py                        parameter grid, ablations, CLI
  datasets/                       labelled question sets
  tracking.py                     optional MLflow logging
frontend/
data/fixtures/                    synthetic transcript for tests
  api.py                          HTTP client with user-facing error messages
  app.py                          Streamlit interface
  format.py                       pure presentation helpers
scripts/
  lib.sh                          process discovery, health probes, ingestion guard
  start.sh                        bring the stack up; idempotent
  stop.sh                         take it down
  restart.sh                      reload code into a running stack
tests/                            the suite; no language model required
```

Not yet present: entity extraction, embedding quality gates, and cross-model transcription retry.

## Getting started

Requires Python 3.12. Newer versions are not recommended — several dependencies
(`torch`, `faiss-cpu`, `ctranslate2`) do not yet publish wheels for 3.13+, and building them
from source is slow or fails outright.

```bash
git clone <repo>
cd voxsearch

uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt

.venv/bin/python -m pytest tests/ -q
```

System dependencies:

```bash
brew install ffmpeg        # required, audio decoding
```

Answering needs an `OPENAI_API_KEY` in `.env` — see [Configuration](#configuration). Without a
usable model, whichever provider is selected, the pipeline returns retrieved passages instead of a
generated answer rather than failing, and the test suite runs unaffected either way (it pins
`VOXSEARCH_LLM_PROVIDER=none` so it can never call out or spend anything).

On Apple Silicon, run Whisper natively rather than in Docker — containers on macOS have no Metal
access, so transcription falls back to CPU.

### Configuration

All settings are environment-overridable with the `VOXSEARCH_` prefix, or via a `.env` file. Copy
`.env.example`, which documents every option and why it exists.

The language model, at minimum:

```bash
VOXSEARCH_LLM_PROVIDER=openai         # openai (default) | none
OPENAI_API_KEY=sk-...                 # not VOXSEARCH_-prefixed: the SDK's own name
VOXSEARCH_OPENAI_MODEL=gpt-4o         # writes answers
VOXSEARCH_OPENAI_JUDGE_MODEL=gpt-4o-mini   # the four judging stages
VOXSEARCH_LLM_TIMEOUT_SECONDS=60      # multiplied by the retry count
```

Confirm both model ids against the current model list — the defaults are a starting point, not a
recommendation. A wrong id shows up as a single startup warning rather than five silently failing
stages, because the service verifies the model once at boot.

The provider is chosen explicitly rather than inferred from whether a key is present. A key set for
another project must not silently start billing this one and sending it transcript excerpts — the
same position `VOXSEARCH_ENABLE_TRACING` takes about tracing.

Everything else:

```bash
VOXSEARCH_CHUNK_SIZE_TOKENS=254
VOXSEARCH_CHUNK_OVERLAP_RATIO=0.20
VOXSEARCH_SILENCE_GAP_SECONDS=2.0
VOXSEARCH_EMBEDDING_MODEL=all-MiniLM-L6-v2
VOXSEARCH_WHISPER_BATCH_SIZE=0        # >0 switches to batched decoding
VOXSEARCH_WHISPER_VAD_FILTER=true
VOXSEARCH_LLM_CONTEXT_TOKENS=8192     # prompt budget for every provider, and a spend cap
```

### Cost and privacy of the hosted provider

Worth reading before the first bill rather than after it.

**What leaves the machine.** Every question sends the question itself plus verbatim transcript
excerpts. Answer generation sends the assembled context — up to about 7,400 tokens. Self-check sends
the passages the answer cited. Relevance scoring sends the retrieved passages in batches of twelve.
Audio never leaves, but its transcribed contents do.

**How many calls a question makes.** With the default configuration — both judging stages on —
a typical question is four to five calls: classify, score relevance, generate, self-check. The worst
case, where the self-check rejects an answer twice and retrieval is retried twice, is roughly sixteen
logical calls and up to twenty-nine HTTP requests, because a malformed structured reply is retried
once.

Three ways to cut that, in descending effect:

| Change | Effect |
|---|---|
| `VOXSEARCH_ENABLE_RERANKING=false` | Removes the highest-volume stage; also the measured-good setting |
| `VOXSEARCH_MAX_ANSWER_RETRIES=1` | Halves the worst case, since each retry regenerates *and* re-audits |
| `VOXSEARCH_ENABLE_LLM_QUERY_ANALYSIS=false` | Falls back to regexes that scored the same for free |

`VOXSEARCH_LLM_CONTEXT_TOKENS` is the prompt budget for both providers and therefore also a spend
cap. It is left at 8192 deliberately: raising it to a large context window would let each question
send an order of magnitude more paid tokens, and would invalidate every measurement in this README,
all of which were taken at 8192.

If cost or privacy is the deciding factor, `VOXSEARCH_LLM_PROVIDER=none` returns retrieved
passages instead of prose and makes no outbound call at all. Restoring a local generator would mean
re-adding a provider, which git history has the shape of; it is not a config flag any more.
pipeline and `none` returns retrieved passages with no model at all.

Batched decoding takes its clip timestamps from the VAD filter and refuses audio longer than
30 seconds without them, so `VOXSEARCH_WHISPER_BATCH_SIZE>0` with `VOXSEARCH_WHISPER_VAD_FILTER=false`
is rejected when the transcriber is constructed rather than hours into an ingestion.

## Running the stack

`scripts/` starts and stops the local processes as a unit. This is the normal way to run
VoxSearch; the individual commands in the sections below are what it runs underneath.

```bash
scripts/start.sh                   # api + frontend
scripts/start.sh --all             # also MLflow
scripts/restart.sh                 # reload code into whatever is currently up
scripts/restart.sh api             # just the API
scripts/stop.sh                    # shut it all down
scripts/start.sh --status          # what is up, on which ports, under which pids
```

Each service is waited on with a real health probe rather than assumed ready once spawned, and its
output goes to `logs/<service>.log`. `--no-wait` returns as soon as the processes exist.

A process counts as this project's only if its working directory is inside the project root, so an
unrelated `uvicorn` holding port 8001 is reported and left alone rather than killed.

**Ingestion is guarded.** Transcription runs inside the API process, so stopping it fails whatever
job is in flight — up to a couple of hours for a full audiobook. All three scripts check the job
table before signalling the API and prompt if anything is running. `--force` skips the prompt; a
non-interactive shell refuses rather than deciding on its own. This applies to `start.sh` too,
which replaces an API that fails its health probe — and a probe can time out on an API that is
merely busy transcribing.

The managed set is `api frontend mlflow`. If you ran an earlier version of this project, it also
knew how to start and stop a local Ollama daemon; that is gone along with the provider. A daemon
left over from then is not touched by these scripts and can be stopped with
`brew services stop ollama`.

| Variable | Default | Purpose |
|---|---|---|
| `VOXSEARCH_PY` | `.venv/bin/python` | Interpreter the services run under |
| `VOXSEARCH_LOG_DIR` | `logs` | Where service logs are written |
| `STOP_TIMEOUT` | `15` | Seconds to wait after SIGTERM before SIGKILL |
| `READY_TIMEOUT` | `120` | Seconds to wait for a health probe; the API loads the embedding model before it binds |

Pass `--docker` to any of them to act on the Compose stack instead of local processes.

## Running the API

```bash
scripts/start.sh api
.venv/bin/python -m uvicorn app.main:app --port 8001    # the same thing, in the foreground
```

Interactive docs at `http://localhost:8001/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Component status, including whether the language model is reachable |
| POST | `/upload-audio` | Upload audio files; returns `202` with a `job_id` |
| POST | `/process-audio/{content_id}` | Re-chunk and re-index audio already uploaded (transcripts come from the cache) |
| GET | `/jobs/{job_id}` | Ingestion status, stage, and progress |
| GET | `/jobs/user/{email}` | A user's jobs |
| GET | `/content` | Library, optionally filtered by `user_email` |
| GET | `/content/{content_id}` | Recording detail with chapter list |
| DELETE | `/content/{content_id}` | Remove a recording, its chunks, and its index |
| POST | `/qa/ask` | Ask a question |
| GET | `/vector-db/stats` | Index statistics for every book |
| GET | `/vector-db/stats/{content_id}` | Index statistics for one recording |

**`book` was renamed to `content` throughout.** The domain was never audiobooks — the library
already held podcast episodes beside novels — and the vocabulary had started to mislead. For one
release the old spellings still work: `/books...` paths are accepted (though absent from the
OpenAPI document, so nothing new gets written against them), and `/qa/ask` accepts `book_id` in the
request body as well as `content_id`. Both are a deliberate pair: a path alias on its own would
imply a compatibility promise the body shape does not honour. Existing databases migrate themselves
on first start.

### Uploading a book in several files

Send every file in **one** request. Each request creates a new book, so uploading files separately
produces one single-chapter book per file rather than one book with several chapters.

Chapter order comes from the filenames, all-or-nothing: if every file yields a distinct number
(`01-…`, `02-…`) those become the chapter numbers; if any file lacks one or two collide, all files
fall back to filename order. A partial numbering is rejected deliberately, because it would silently
reorder the book — and chapter numbers drive the spoiler filter.

Filename order, not upload order, is authoritative. Upload order is not persisted, so honouring it
during ingestion while the audio listing and reprocessing used filename order would assign the same
file different chapters in different places.

Ingestion is asynchronous because transcription takes minutes for long recordings — upload returns
immediately and the job is polled:

```bash
curl -X POST http://localhost:8001/upload-audio \
  -F "files=@01-chapter.mp3" -F "files=@02-chapter.mp3" -F "files=@03-chapter.mp3" \
  -F "title=The Lighthouse at Kessel Point" -F "user_email=reader@example.com"

curl http://localhost:8001/jobs/<job_id>

curl -X POST http://localhost:8001/qa/ask -H 'Content-Type: application/json' \
  -d '{"query": "How many years did the keeper serve?", "content_id": "<content_id>", "until_chapter": 2}'
```

Answers carry the passages they were drawn from and playback references for the passages the answer
actually cites — a refusal returns none rather than pointing at audio it did not use.

Progress is reported per file during transcription — `file 3 of 5 done, ~11 min left` — with an
estimate extrapolated from the files already finished. The same lines are logged by the API process,
so a terminal running the server shows the same progress:

```
INFO app.services.ingestion: transcribing 3/5: odyssey_03_homer_butler_64kb.mp3
INFO app.services.ingestion:   done 3/5 — 23.1 min audio at 5.6x realtime, ~11 min left
```

Background jobs run inside the API process, so a restart interrupts any ingestion in flight. Such
jobs are marked failed at startup rather than left reporting progress forever; resubmit the upload.

## Running the interface

```bash
scripts/start.sh
```

Or the same two processes by hand, one per terminal:

```bash
.venv/bin/python -m uvicorn app.main:app --port 8001                        # terminal 1
.venv/bin/python -m streamlit run frontend/app.py --server.port 8501        # terminal 2
```

The port has to be given explicitly for the frontend to be the same process the scripts manage.

Then open `http://localhost:8501`.

The sidebar holds the listening-progress control, because it applies to every question — set it to a
chapter or a timestamp and answers never reveal anything past that point. Each answer shows the
passages it cites with an audio player seeked to the right moment, and an expandable panel with the
verification result, how many passages were searched, and how many retries it took.

Citations are book-absolute while each uploaded file starts at zero, so playback offsets are
converted back to file-relative before seeking.

## Tracking experiments

```bash
python -m evaluation.sweep --chunk-sizes 64,128,192 --track
mlflow ui --port 5001
```

Each configuration becomes a run with its parameters, 22 metrics, and the per-question report as an
artifact. The random baseline and lift are logged as metrics rather than left in a terminal, because
a score without its chance level is uninterpretable once the context is gone.

Tracking is optional — if MLflow is missing or its server is unreachable, the evaluation still runs
and warns.

## Tracing

Off by default. Turned on, every question becomes one trace: the graph nodes it passed through,
each model call with its prompt and answer, token counts, and the split between time spent reading
the prompt and time spent writing the reply.

Get a key from [smith.langchain.com](https://smith.langchain.com) → Settings → API keys, then put
it in `.env` alongside the other settings:

```bash
# .env
VOXSEARCH_ENABLE_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
```

Or pass it for one run, without a file:

```bash
LANGSMITH_API_KEY=lsv2_pt_... VOXSEARCH_ENABLE_TRACING=true scripts/start.sh api
```

Either way the API logs `tracing enabled:` at startup, and warns instead if the key is missing —
it will not run silently pretending to trace. `.env` is gitignored; do not commit a key.

| Variable | Default | Purpose |
|---|---|---|
| `VOXSEARCH_ENABLE_TRACING` | `false` | The decision about whether anything leaves the machine |
| `VOXSEARCH_TRACING_PROJECT` | `voxsearch` | LangSmith project name |
| `VOXSEARCH_TRACING_HIDE_IO` | `false` | Send structure, timings and token counts, withhold prompt and answer text |
| `LANGSMITH_API_KEY` | — | Required. Not `VOXSEARCH_`-prefixed: it is LangSmith's own name |

**What this costs you in privacy.** Prompts carry transcript excerpts, so enabling this uploads
your listeners' audio content, their questions, the generated answers, and `user_email` to
LangChain's servers. `VOXSEARCH_TRACING_HIDE_IO=true` withholds the text while still sending node
names, graph shape, durations and token counts — redaction, not local operation.

**What is free and what is not.** The `langsmith` SDK is free and already a dependency. The hosted
service has a free tier of one seat and 5,000 traces a month. Self-hosting LangSmith is an
Enterprise add-on requiring a sales-issued licence key and a Kubernetes cluster, and the default
install still calls home to verify that licence — it is not a `docker compose up`.

If you want the same visibility without the egress, the instrumentation is deliberately backend-agnostic:
MLflow's tracing is already installed here and runs against the local server on port 5001, and the
LangSmith SDK itself can export over OTLP to a local collector with `LANGSMITH_TRACING_MODE=otel`.

Tracing never costs you an answer. An unreachable endpoint or a rejected key produces a warning and
the query is served regardless — verified by pointing it at a closed port.

## Containers

```bash
docker compose up -d
```

Brings up the API (8001), the interface (8501), and MLflow (5001). `OPENAI_API_KEY` is passed
through from the host rather than written into the file. Models are cached
in a named volume so rebuilding after a code change does not re-download them, and torch is
installed from the CPU-only index, which keeps roughly 2 GB of unusable CUDA libraries out of the
image.

**These files have not been built.** No Docker daemon was available on the machine where they were
written, so treat them as a reviewed draft rather than a tested artifact. What was checked
statically: the API package imports nothing excluded by `.dockerignore`, the frontend imports nothing
from the backend, the torch pins agree, and every `VOXSEARCH_*` variable in the compose file maps to
a real setting.

Compose is also the wrong way to develop on macOS: Docker there runs a Linux VM with no Metal access,
so Whisper falls back to plain CPU. Use a local virtualenv for development and containers
to hand someone a working system.

## Notable design decisions

**Chunk size is bounded by the embedding model, not by preference.** `all-MiniLM-L6-v2`
accepts 256 tokens, of which `[CLS]` and `[SEP]` consume two. Feeding it larger chunks
truncates them silently — the index would cover only part of the text while the database
stored all of it. The chunker therefore targets 254 tokens and counts with the model's own
tokenizer rather than by whitespace, which underestimates by ~30% on prose and more than 2×
on text dense with unfamiliar proper nouns.

**Chapter boundaries are hard splits, for correctness.** A chunk spanning two chapters must
be assigned a single `chapter_id`, which means it necessarily contains text from the other
chapter. That leaks content past the spoiler filter, so the chunker never crosses a chapter
boundary even when doing so leaves a short chunk. Silence gaps of 2 seconds or more are
treated the same way, since they mark scene breaks in practice.

**Vector search is re-ranked by an LLM because embeddings cannot represent negation.**
Cosine similarity between "the keeper watched the storm" and "the keeper did *not* watch the
storm" measures 0.87 — higher than a correct paraphrase of the original. Retrieval alone
will return passages that contradict the question, so an LLM scores each candidate before it
reaches the generator.

**Spoiler filtering is a prefix range, not a post-filter.** FAISS indexes vectors and integer
IDs only — it has no metadata predicates. Rather than over-fetching and discarding illegal
results (whose recall collapses when a listener is early in a book, since almost everything
retrieved is then out of bounds), chunks are stored in `(chapter_id, start_time)` order. Both
filter dimensions are monotonic in that ordering, so everything a listener may see is a
contiguous prefix, located by binary search and passed to FAISS as an `IDSelectorRange`.
Filtering is exact, costs no measurable time, and always returns a full `top_k`.

The ordering this relies on fails silently rather than loudly — an out-of-order index returns
forbidden chunks without error — so it is asserted when the index is built, including the case
of multi-file uploads whose timestamps restart at zero for each file.

**Retrieval alone is not trusted to rank correctly.** On a direct factual question against the
test fixture, the chunk containing the answer ranked third; two chunks answering nothing
scored higher. A similarity threshold cannot fix this, because it cannot distinguish an
off-topic chunk from an on-topic non-answer — both appear as a number. Hence `top_k > 1` and an
LLM re-ranking stage before generation.

**Relevance judgements must carry evidence.** Asked to label excerpts directly, an 8B model calls
almost everything a direct answer — including excerpts with 0.13 cosine similarity to the
question. So the re-ranker must quote the sentence that states the answer, and that quote is
checked against the excerpt in code; an unquotable claim is demoted. Judgements are categorical
rather than numeric (`answers` / `context` / `tangential` / `irrelevant`) because models are
poorly calibrated on continuous scales, and the label-to-score mapping stays auditable.

**LLM re-ranking was measured as harmful with a local 8B model, and is on again with a hosted one —
which is a bet, not a finding.** Running the evaluation harness with and without it
(`--ablate-rerank`), holding everything else fixed, made every metric worse: hit@1 0.75 → 0.50,
MRR 0.88 → 0.61, and hit@5 1.00 → 0.75 — meaning the filter discarded the correct passage in a
quarter of questions — while adding 14.4 seconds per query. Precision fell too, so it was not
trading recall for precision.

The diagnosis was specific: an 8B model labelled a passage with 0.126 cosine similarity as directly
answering the question. A frontier judge is exactly what that failure was waiting for, so switching
providers is a reason to re-enable it. But **the ablation has not been re-run**, and the failure mode
is silent — retrieval quietly gets worse while answers still read well. The command is one line and
it is in [Evaluating retrieval](#evaluating-retrieval); until it has run, this is the one claim in
this README resting on reasoning rather than measurement.

The same applies to LLM query classification, which tied the free regexes exactly (0.92 each, the
same single miss) at +3.2s per query. That comparison was biased toward the rules — they were written
after seeing the fixture — so it deserves re-running against phrasing they were not written for.

**Every LLM stage fails open, and no provider falls back to another.** An unavailable or malformed
judgement keeps all retrieved chunks rather than discarding them, and an unavailable generator returns
the excerpts themselves. A broken model degrades the answer; it does not empty the context or fail the
request. Nothing raises: a rate limit, an expired key and a refusal all produce the same "no model"
result the nodes already handle.

A provider is never silently swapped for a different one. An unusable OpenAI configuration degrades to
returning passages rather than quietly billing — or loading — a backend nobody asked for. A status that
cannot recover inside a request (401, 403, 404) marks the client unusable for the rest of the process,
so the remaining stages of the same question stop paying for calls that cannot succeed and `/health`
stops claiming to work.

**Two providers, and the model split falls on a seam that already existed.** `complete()` has exactly
one caller — answer generation — and `structured()` has the other four. So one client holding two model
names gives prose the stronger model and judging the cheaper one, with no change to any node, the
graph, or the service container. OpenAI's strict schema mode needs every property required and no
additional properties, which two of the schemas violate because they have defaulted fields; that is
fixed by transforming the schema inside the client, so the nodes and their models stay untouched.

**Answer verification is mostly deterministic.** The specification routes four self-checks through
the language model; three of them are decidable in code from the answer text and the passages the
model was shown. Citation markers are parsed and compared against the passages actually supplied,
so a plausible-looking but invented citation is caught by set membership rather than by asking the
model whether it made one up. Spoiler compliance is verified the same way. Citation coverage is
measured per sentence rather than per answer, because a two-claim answer with a single citation
satisfies "at least one citation" while leaving half of itself unattributed.

Only grounding requires the model, and there its task is to *locate* the sentence supporting each
claim rather than to rule on whether the answer is grounded — the quote is then verified against
the context in code. Decomposing an answer into individually-evidenced claims catches a failure
whole-answer checking cannot: two separately true facts welded into one false statement.

**Retries regenerate rather than restart.** A failed self-check loops back to generation, not to
query analysis, because the failures it detects are generation faults — one model call instead of
four. After two attempts the answer is returned with an explicit caveat rather than discarded.

**Retrieval parameters are measured, not assumed.** Chunk size, overlap ratio, `top_k`, and the
relevance threshold are all configurable and tuned against a labelled evaluation set rather than
inherited from defaults. Ground truth is anchored to **audio time spans rather than chunk ids**,
so labels survive re-chunking — otherwise sweeping chunk size, the harness's main purpose,
silently invalidates every label.

**Every retrieval score is reported beside its random baseline.** Retrieving *k* of *n* chunks is
a large fraction of a small corpus, so a meaningless retriever scores well; the exact probability
that *k* random chunks contain a relevant one is printed next to each result. Labelling errors are
also separated from retrieval failures — a question with no relevant chunk anywhere in the index
is reported as unanswerable rather than counted as a miss, since a typo'd timestamp otherwise
depresses every configuration equally and looks like a genuine finding.

## Status

Under active development.

| Area | State |
|---|---|
| Token-aware chunking with timestamp mapping | Implemented |
| Embedding generation | Implemented |
| FAISS index, persistence, spoiler-filtered search | Implemented |
| Configuration | Implemented |
| LangGraph query pipeline | Implemented |
| Retrieval evaluation harness, with ablation support | Implemented; needs a book-length corpus to give trustworthy absolute scores |
| Context assembly and answer generation | Implemented |
| Requery loop with retry cap | Implemented |
| LLM relevance re-ranking | Implemented and **on with a hosted provider** — measured harmful with a local 8B model, not yet re-measured |
| Self-check and answer-quality retry loop | Implemented |
| LLM query classification | Implemented and **on with a hosted provider** — tied the rule-based baseline at +3.2s, not yet re-measured |
| Rule-based query classification | Implemented |
| REST API, SQLite metadata, background job tracking | Implemented |
| Audio transcription with quality gate | Implemented |
| Chapter detection and book-absolute timestamps | Implemented, filename-based |
| Cross-model transcription retry | Deferred — the gate has not yet fired on real input |
| Embedding quality gates and NER | Planned |
| Streamlit interface with citation playback | Implemented |
| MLflow experiment tracking | Implemented, optional |
| Docker and Compose | Written, **never built** — no Docker daemon available here |
| Authentication | Not implemented — `user_email` is caller-asserted |

Suitable for local use only: there is no authentication, and transcription shares a process with
query answering, so a long ingestion competes for CPU with answering questions.

Measured on an Apple M3: a query takes 2–3 seconds when the answer passes self-check on the first
attempt, and 18–33 seconds when it needs a retry. That exceeds the 15-second target the original
specification set, and the cause is the number of sequential model calls rather than any one of
them.

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
```

About fifteen seconds, **no language model required**. Tests run against
`data/fixtures/kessel_point.json`, a synthetic three-chapter transcript with known timestamps, so
chunk boundaries, chapter isolation, and timestamp mapping can be asserted exactly without audio.

Language-model stages are exercised through a scripted stand-in that returns canned output and
records the prompts it was given — which is how a test can assert that the assembled context
actually reached the model, rather than merely that an answer came back. Running the suite
therefore needs no 4.7 GB download.

### Evaluating retrieval

```bash
python -m evaluation.sweep --chunk-sizes 128,192,254 --failures
python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank      # needs a configured provider
python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis    # needs a configured provider
```

The ablation flags run each configuration with and without a component, holding everything else
fixed, and report the quality delta beside the latency cost. This is how both disabled stages came
to be disabled.

Absolute scores on the bundled dataset are **not** trustworthy: 12 questions over a 17-chunk
corpus means retrieving 5 covers a large fraction of everything, so the random baseline printed
next to each score is high. Relative comparisons within one corpus size are meaningful; comparing
across chunk sizes is not, because changing chunk size changes corpus size and therefore the
baseline itself.
