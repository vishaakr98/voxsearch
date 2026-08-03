# VoxSearch

Agentic RAG engine for audio content. Upload an audiobook, podcast, lecture, or interview;
VoxSearch transcribes it, indexes it, and answers natural-language questions about it with
citations back to the exact chapter and timestamp.

Runs entirely locally — no cloud services, no API keys, no per-query cost.

## Two things that make it more than a RAG demo

**Spoiler-aware retrieval.** Answers can be restricted to the portion of the audio a
listener has actually reached. Pass `until_chapter` or `until_time_seconds` and retrieval
never surfaces content from beyond that point — useful for fiction, serialized podcasts, and
course material released on a schedule.

**Self-correcting pipelines.** Both the ingestion and query workflows validate their own
output and route to remediation when a check fails, rather than passing bad data downstream.
A poor transcription triggers re-transcription with different model architectures; collapsed
embeddings trigger re-chunking; insufficient retrieval triggers query rewriting; an
ungrounded answer is caught before it reaches the user. Every loop is retry-capped.

## Stack

| Component | Tool |
|---|---|
| Orchestration | LangGraph (stateful graphs, conditional routing) |
| LLM | Ollama — Llama 3 / Mistral, local |
| Transcription | Faster-Whisper, with OpenAI Whisper + Wav2Vec2 for cross-validation |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| Vector search | FAISS |
| NER | spaCy |
| Metadata | SQLite |
| API | FastAPI |
| Frontend | Streamlit |
| Experiment tracking | MLflow |
| Packaging | Docker Compose |

## Architecture

Two LangGraph state machines. Diamonds are conditional edges; every retry loop is capped at
2 attempts before proceeding with the best available result.

### Ingestion

```
audio -> transcribe -> validate quality -<> chunk -> embed -> quality gate -<> store
                            |                                      |
                            v                                      v
                    cross-model retry                        remediate
                 (Whisper, Wav2Vec2; keep best)        (re-chunk / swap model)
```

Chunks carry `chapter_id`, `start_time`, `end_time`, and extracted entities. Embedding
quality gates check vector dimensions, pairwise similarity range, distributional diversity,
and whether chapter centroids are separable.

### Query

```
question -> analyse -> spoiler filter -> FAISS search -> score relevance -<> assemble -> generate -> self-check -<> answer
                                              ^                 |                                        |
                                              |                 v                                        v
                                              +---------- rewrite query                          retry with feedback
```

Query analysis classifies type (factual / analytical / summary / specific) and scope, which
sets `top_k` — 3 for a narrow factual lookup, up to 15 for a chapter summary. An LLM then
scores each retrieved chunk for relevance and discards weak matches before generation.

## Project layout

```
app/
  config.py                  env-driven settings and thresholds
  nodes/
    transcription/           transcribe, validate, cross-model comparison
    chunking/                token-aware chunking, NER, chapter detection
    embedding/               embedding generation, quality checks, remediation
    retrieval/               query analysis, spoiler filter, FAISS search, re-ranking
    generation/              context assembly, answer generation, self-check
  graphs/                    LangGraph definitions and shared state
  services/                  FAISS, SQLite, MLflow, job tracking
  api/                       routes and schemas
frontend/                    Streamlit app
data/fixtures/               synthetic transcript for tests
tests/
```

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
| LangGraph query pipeline (retrieval path) | Implemented |
| Query classification | Implemented, rule-based; LLM version planned |
| Retrieval evaluation harness | Implemented; needs a book-length corpus to give trustworthy absolute scores |
| Context assembly and answer generation | Implemented |
| Requery loop with retry cap | Implemented |
| LLM relevance re-ranking | Implemented but **disabled by default** — ablation measured it as harmful (see below) |
| Self-check and answer-quality retry loop | Implemented |
| LLM query classification | Implemented but **disabled by default** — matched the rule-based baseline exactly, at +3.2s |
| Audio transcription | Next |
| API, frontend, containers | Planned |

Ingestion currently accepts Whisper-shaped segment data; the transcription front-end that
produces it is not yet wired up.

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
```

Tests run against `data/fixtures/kessel_point.json`, a synthetic three-chapter transcript
with known timestamps, so chunk boundaries, chapter isolation, and timestamp mapping can be
asserted exactly without requiring audio or model downloads beyond the tokenizer.
