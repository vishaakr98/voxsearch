# VoxSearch

Agentic RAG engine for audio content. Give it a transcript with timestamps and it indexes the
recording, then answers natural-language questions with citations back to the exact chapter and
timestamp.

Runs entirely locally — no cloud services, no API keys, no per-query cost.

**Work in progress.** The retrieval and answering pipeline is built and tested. Audio
transcription is not yet wired up, so ingestion currently accepts Whisper-shaped segment data
rather than an audio file. See [Status](#status) for what exists.

## Two things that make it more than a RAG demo

**Spoiler-aware retrieval.** Answers can be restricted to the portion of the audio a
listener has actually reached. Pass `until_chapter` or `until_time_seconds` and retrieval
never surfaces content from beyond that point — useful for fiction, serialized podcasts, and
course material released on a schedule. Implemented as a prefix range over the index, so
filtering is exact and costs no measurable time.

**Components are measured, not assumed.** Every stage that costs latency has to earn it against
an evaluation harness, and two of the four language-model stages were **switched off after
measurement showed they did not pay** — one of them made retrieval materially worse. The
architecture below reflects what survived that, not what seemed reasonable to build.

## Stack

| Component | Tool | State |
|---|---|---|
| Orchestration | LangGraph (stateful graphs, conditional routing) | in use |
| LLM | Ollama — Llama 3, local | in use |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`, 384-dim) | in use |
| Vector search | FAISS (`IndexFlatIP`, exact) | in use |
| Transcription | Faster-Whisper, with Whisper + Wav2Vec2 for cross-validation | planned |
| NER | spaCy | planned |
| Metadata | SQLite | planned |
| API | FastAPI | planned |
| Frontend | Streamlit | planned |
| Experiment tracking | MLflow | planned |
| Packaging | Docker Compose | planned |

## Architecture

`-<>` marks a conditional edge. Every retry loop is capped at 2 attempts before proceeding with
the best available result.

### Ingestion — built

```
segments -> chunk -> embed -> build index -> persist
```

Chunking is token-aware against the embedding model's own tokenizer, splits hard at chapter
boundaries and at silence gaps, and maps each chunk back to the source segments for its
timestamps. Chunks carry `chapter_id`, `start_time`, `end_time`, and token count.

### Ingestion — planned

```
audio -> transcribe -> validate quality -<> [chunk -> embed] -> quality gate -<> store
                            |                                        |
                            v                                        v
                    cross-model retry                          remediate
                 (Whisper, Wav2Vec2; keep best)          (re-chunk / swap model)
```

Transcription, entity extraction, and the embedding quality gates are not implemented. Note that
the transcription gate cannot use WER or ROUGE-L as originally specified — both need a reference
transcript, which does not exist for a user upload — so it will use Whisper's own confidence
signals, repetition heuristics, and cross-model agreement instead.

### Query — built

```
question -> classify -> spoiler filter -> FAISS search -> [score relevance] -<> assemble -> generate -> self-check -<> answer
                                                ^                  |                                        |
                                                |                  v                                        v
                                                +----------- rewrite query                          retry with feedback
                                                             (max 2)                                 (max 2, then disclaim)
```

Query classification decides type (factual / analytical / summary / specific) and scope, which
sets `top_k` — 3 for a narrow factual lookup, up to 15 for a chapter summary. It is **rule-based**;
an LLM classifier exists but is disabled, having matched the rules exactly at +3.2s per query.

`[score relevance]` is **disabled by default** and passes chunks through untouched. It is retained
behind a config flag because the reasoning for it is sound and a different judge model may
vindicate it, but with an 8B local model an ablation measured it as harmful — see
[Notable design decisions](#notable-design-decisions).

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
    chunking/chunk.py             token-aware chunking with timestamp mapping
    embedding/embed.py            batched encoding, token-budget assertion
    retrieval/
      query_analysis.py           rule-based and LLM classification
      spoiler_filter.py           listener progress -> index prefix cutoff
      faiss_search.py             query embedding and filtered search
      relevance_score.py          LLM re-ranking (disabled by default)
      requery.py                  query rewriting for the retry loop
    generation/
      context_assembly.py         ordering, deduplication, budget trimming
      generate.py                 answer generation with fallback
      self_check.py               citation, spoiler, coverage, grounding checks
  services/
    faiss_service.py              index build, persistence, range-filtered search
    llm_service.py                Ollama client, schema-constrained output, NullLLM
evaluation/
  metrics.py                      hit@k, recall@k, MRR, nDCG, random baseline
  dataset.py                      time-anchored ground truth and validation
  runner.py                       one configuration -> one result
  sweep.py                        parameter grid, ablations, CLI
  datasets/                       labelled question sets
data/fixtures/                    synthetic transcript for tests
tests/                            209 tests, no model download required
```

Planned and not yet present: `app/nodes/transcription/`, `app/api/`, `frontend/`, and the SQLite,
MLflow, and job-tracking services.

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

Later phases add these system dependencies:

```bash
brew install ollama ffmpeg
ollama pull llama3
```

On Apple Silicon, run Ollama and Whisper natively rather than in Docker — containers on
macOS have no Metal access, so inference falls back to CPU.

### Configuration

All settings are environment-overridable with the `VOXSEARCH_` prefix, or via a `.env` file:

```bash
VOXSEARCH_CHUNK_SIZE_TOKENS=254
VOXSEARCH_CHUNK_OVERLAP_RATIO=0.20
VOXSEARCH_SILENCE_GAP_SECONDS=2.0
VOXSEARCH_EMBEDDING_MODEL=all-MiniLM-L6-v2
```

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

**LLM re-ranking is implemented and turned off, because it was measured rather than assumed.**
Running the evaluation harness with and without it (`--ablate-rerank`), holding everything else
fixed, made every metric worse: hit@1 0.75 → 0.50, MRR 0.88 → 0.61, and hit@5 1.00 → 0.75 —
meaning the filter discarded the correct passage in a quarter of questions — while adding 14.4
seconds per query. Precision fell too, so it was not trading recall for precision. The code
remains behind a config flag with the measurement recorded beside it, so re-enabling is a
deliberate act rather than an oversight. A purpose-built cross-encoder may well succeed where an
8B generalist judge did not; that is a separate experiment.

**Every LLM stage fails open.** An unavailable or malformed judgement keeps all retrieved chunks
rather than discarding them, and an unavailable generator returns the excerpts themselves. A
broken model degrades the answer; it does not empty the context or fail the request.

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
| LLM relevance re-ranking | Implemented but **disabled by default** — ablation measured it as harmful (see below) |
| Self-check and answer-quality retry loop | Implemented |
| LLM query classification | Implemented but **disabled by default** — matched the rule-based baseline exactly, at +3.2s |
| Rule-based query classification | Implemented |
| Audio transcription and chapter detection | Next |
| Ingestion quality gates and NER | Planned |
| API, frontend, containers, experiment tracking | Planned |

Ingestion currently accepts Whisper-shaped segment data; the transcription front-end that
produces it is not yet wired up. There is no HTTP interface — the pipeline is driven from Python.

Measured on an Apple M3: a query takes 2–3 seconds when the answer passes self-check on the first
attempt, and 18–33 seconds when it needs a retry. That exceeds the 15-second target the original
specification set, and the cause is the number of sequential model calls rather than any one of
them.

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
```

209 tests, about three seconds, **no language model required**. Tests run against
`data/fixtures/kessel_point.json`, a synthetic three-chapter transcript with known timestamps, so
chunk boundaries, chapter isolation, and timestamp mapping can be asserted exactly without audio.

Language-model stages are exercised through a scripted stand-in that returns canned output and
records the prompts it was given — which is how a test can assert that the assembled context
actually reached the model, rather than merely that an answer came back. Running the suite
therefore needs no 4.7 GB download.

### Evaluating retrieval

```bash
python -m evaluation.sweep --chunk-sizes 128,192,254 --failures
python -m evaluation.sweep --chunk-sizes 64 --ablate-rerank      # needs Ollama
python -m evaluation.sweep --chunk-sizes 64 --ablate-analysis    # needs Ollama
```

The ablation flags run each configuration with and without a component, holding everything else
fixed, and report the quality delta beside the latency cost. This is how both disabled stages came
to be disabled.

Absolute scores on the bundled dataset are **not** trustworthy: 12 questions over a 17-chunk
corpus means retrieving 5 covers a large fraction of everything, so the random baseline printed
next to each score is high. Relative comparisons within one corpus size are meaningful; comparing
across chunk sizes is not, because changing chunk size changes corpus size and therefore the
baseline itself.
