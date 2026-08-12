import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# How the machine is divided between concurrently transcribed files. Capped at four because the
# gain flattens once every performance core is busy, and because each concurrent file holds its
# own decode state.
_CORES = os.cpu_count() or 4
_PARALLEL_FILES = max(1, min(4, _CORES // 2))
_THREADS_PER_FILE = max(1, _CORES // _PARALLEL_FILES)


class Settings(BaseSettings):
    # populate_by_name lets an aliased field still be set by its own name, which keeps
    # Settings(langsmith_api_key=...) working in tests alongside the LANGSMITH_API_KEY alias.
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="VOXSEARCH_", extra="ignore", populate_by_name=True
    )

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 64

    # Model loading normally contacts Hugging Face to check the cache is current. With
    # enable_tracing off, that is the only network traffic the service makes. Set true once models
    # are cached to load from disk only — required for a genuinely offline deployment, and faster
    # to start.
    offline_models: bool = False

    chunk_size_tokens: int = 254
    chunk_overlap_ratio: float = 0.20
    silence_gap_seconds: float = 2.0

    # Recordings whose index stays resident. Each entry holds the vectors and every chunk's text —
    # roughly 2-3 MB for a 12-hour recording — so an unbounded cache grows with the library rather than
    # with what is actually being read.
    index_cache_size: int = 8

    whisper_model: str = "base"
    whisper_device: str = "cpu"
    # int8 rather than float32: CTranslate2 has no Metal backend, so Whisper is CPU-bound on
    # Apple Silicon and quantisation is where the speed comes from.
    whisper_compute_type: str = "int8"
    whisper_vad_filter: bool = True
    # 0 runs Whisper sequentially. A positive value uses faster-whisper's batched pipeline, which
    # measured 14.6x realtime against 5.6x on a LibriVox recording — 48 minutes instead of 127 for
    # a 12-hour recording. The cost is coarser segments (26s average versus 4s), so a citation can start
    # playback up to ~26s before the line it refers to. Off by default: citation precision is a
    # headline feature, and this is a per-recording decision, not a global one.
    whisper_batch_size: int = 0
    # What `fast=true` on an upload means. Batching is offered per recording rather than set globally,
    # so this is the size that choice selects, not a default applied to everything.
    whisper_fast_batch_size: int = 8
    # Beam width. Measured on a full LibriVox chapter, greedy decoding runs 1.47x faster and
    # changes ~4% of transcribed words; whether those words are better or worse is what
    # `evaluation.bench_transcription wer` exists to answer. Left at Whisper's default until it
    # does — a 1.5x speedup is not worth an unmeasured accuracy regression.
    whisper_beam_size: int = 5
    # Empty auto-detects, which costs one encoder pass per file. Naming the language skips it, and
    # the multilingual "base" checkpoint needs it to skip: base.en would short-circuit on its own.
    whisper_language: str = ""
    # How many of a recording's files are transcribed at once, and how CTranslate2 is told to divide
    # the machine between them. One file cannot keep eight cores busy: measured over four chapters
    # of real narration on an M3, four files at two threads each ran 1.44x faster than one file
    # using every core, while two files at four threads each was *slower* than sequential. The
    # split matters, so both are derived from the core count rather than guessed, and
    # num_workers must match the pool size or CTranslate2 serialises the calls anyway.
    #
    # Unlike batching this costs nothing in quality — the files are independent and the transcript
    # is identical, only the order of completion changes.
    whisper_parallel_files: int = _PARALLEL_FILES
    whisper_cpu_threads: int = _THREADS_PER_FILE
    # CTranslate2 serialises concurrent transcribe() calls unless it was built to expect them, so
    # this has to match the pool size or the parallelism above buys nothing.
    whisper_num_workers: int = _PARALLEL_FILES

    # Whisper's own published decoding thresholds, reused rather than invented. OpenAI derived
    # them empirically to detect failed decodes, which is exactly what the gate needs.
    min_avg_logprob: float = -1.0
    max_compression_ratio: float = 2.4
    max_no_speech_prob: float = 0.6
    max_low_confidence_ratio: float = 0.3
    max_silence_ratio: float = 0.3
    repetition_ngram: int = 5
    max_ngram_repeats: int = 3

    # Which backend answers questions. Explicit rather than inferred from whether a key happens to
    # be present, for the same reason enable_tracing is explicit: a key set for another project must
    # not silently start billing this one and shipping transcript excerpts. "none" is not
    # decoration — it is how the test suite, CI and a demo laptop say "no model, return passages"
    # without having to unset a key.
    llm_provider: Literal["openai", "none"] = "openai"

    # ---------------------------------------------------------------- openai
    # Aliased so it is read as OPENAI_API_KEY, the name the SDK and every other tool already use;
    # prefixing would mean holding one secret under two names. Same reasoning as langsmith_api_key
    # below, and the alias is what lets the key live in .env at all.
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    # Two models, split along the LLM Protocol's own seam: complete() writes the answer and has
    # exactly one caller, structured() does the four judging stages. Prose gets the stronger model;
    # labelling a chunk and copying a supporting sentence do not need it.
    #
    # Confirm both against the current model list before trusting them — they are a starting point,
    # not a recommendation, and warm() will report a wrong id as a startup warning.
    openai_model: str = "gpt-4o"
    openai_judge_model: str = "gpt-4o-mini"
    # Empty means the SDK's own default. Exists so Azure and proxy deployments do not have to
    # borrow llm_host, which means something else entirely.
    openai_base_url: str = ""
    # Explicit so 429 and 5xx behaviour is a decision rather than whatever the SDK ships. Note this
    # multiplies llm_timeout_seconds: 120s x 3 attempts is a six-minute worst case inside a
    # synchronous /qa/ask, which is why .env.example suggests lowering the timeout.
    openai_max_retries: int = 2
    # Newer models reject an explicit temperature and allow only their default. That does not need
    # configuring: the 400 is recognised and the field dropped for that model from then on. This
    # switch is the blunt version — false never sends one, to any model.
    openai_send_temperature: bool = True

    # ---------------------------------------------------------------- generation
    llm_temperature: float = 0.0
    # The second sample when a structured reply fails to parse or validate. Deliberately not 0.0:
    # the first attempt already ran there, and re-sending an identical request to a deterministic
    # sampler cannot succeed where it just failed — it only doubles the bill. Low enough that the
    # reply stays on-task, high enough that it is genuinely a different sample.
    llm_resample_temperature: float = 0.3
    llm_timeout_seconds: float = 120.0
    # The prompt budget. Context assembly trims to llm_context_tokens - llm_answer_reserve_tokens.
    #
    # Left at 8192 deliberately. It is now also a spend cap: raising it to a 128k window would let
    # generation and self-check send an order of magnitude more paid tokens per question, and would
    # change the behaviour of a pipeline whose measurements were all taken here.
    llm_context_tokens: int = 8192
    llm_answer_reserve_tokens: int = 800

    # On with a hosted provider. Ablation on the Kessel fixture measured this as *harmful* with
    # llama3 8B — hit@1 0.75 -> 0.50, MRR 0.88 -> 0.61, at +14.4s per query — because an 8B model
    # labelled a chunk with 0.126 cosine similarity as directly answering the question. A frontier
    # judge is the thing that failure was waiting for.
    #
    # Not yet re-measured: run `evaluation.sweep --ablate-rerank` against a real recording. If hit@1 is
    # still lower with this on, turn it back off. The reason it was ever off was measurement.
    enable_reranking: bool = True
    relevance_threshold: float = 0.4
    relevance_batch_size: int = 12
    min_relevant_chunks: int = 2
    max_requeries: int = 2
    requery_top_k_increment: int = 5

    # On with a hosted provider. Tied the rule-based classifier exactly (0.92 each, same single
    # miss) at +3.2s with llama3 — but those regexes were written after seeing the fixture, so the
    # comparison was biased toward them. Worth re-running on phrasing they were not written against.
    enable_llm_query_analysis: bool = True
    enable_self_check: bool = True
    max_answer_retries: int = 2
    min_citation_coverage: float = 0.5

    # Tracing to LangSmith. Off by default, and deliberately its own flag rather than deferring to
    # LangSmith's own LANGSMITH_TRACING: the SDK is already importable here as a transitive
    # dependency of langgraph, so that variable appearing in the environment alongside an API key
    # would start shipping prompts and answers without a line of code changing. This flag is the
    # decision about whether anything leaves the machine, and it is made here.
    #
    # Enabling it sends prompts, completions and request metadata to LangChain's servers. Prompts
    # carry transcript excerpts, so that is the listener's audio in someone else's datacentre.
    # Model-driven retrieval. Off until an ablation justifies it, following the same discipline
    # every other LLM stage here ships under — and with a sharper reason: an agent multiplies calls
    # per question against a paid API, so a retrieval gain bought at 4x spend is a finding, not a
    # win. `no_tool_call_rate` is the number that should decide it.
    enable_agentic_retrieval: bool = False
    # The agent's search budget. `tools_condition` routes purely on whether the last message
    # carries tool_calls and has no budget concept, so without this the only bound is wall clock
    # and spend — recursion_limit defaults to 10007. Same shape as max_requeries, for the same
    # reason: an exhausted loop must terminate by design rather than by exhaustion.
    max_tool_calls: int = 4

    enable_tracing: bool = False
    tracing_project: str = "voxsearch"
    # Aliased so it is read as LANGSMITH_API_KEY rather than VOXSEARCH_LANGSMITH_API_KEY: that is
    # the name LangSmith's own tooling uses, and prefixing it would mean holding the same secret
    # under two names. The alias also means it can live in .env beside the other settings —
    # without it, a key written there is read by nobody, since pydantic-settings parses .env for
    # this class but never puts what it finds into the environment where the SDK looks.
    langsmith_api_key: str = Field(default="", validation_alias="LANGSMITH_API_KEY")
    # Sends structure, timings and token counts while withholding prompt and completion text.
    # Worth knowing this is redaction, not privacy: node names, graph shape, durations and token
    # counts still leave the machine.
    tracing_hide_io: bool = False

    data_dir: Path = PROJECT_ROOT / "data"
    faiss_store_dir: Path = PROJECT_ROOT / "faiss_store"
    database_path: Path = PROJECT_ROOT / "data" / "voxsearch.db"
    # **Deliberately not database_path.** MetadataStore opens short-lived connections with a 30s
    # timeout and no WAL, so a long-lived checkpointer write transaction would make an ingestion
    # write block for thirty seconds and then fail. Different lifecycle too: conversations are
    # prunable, the library is not.
    checkpoint_path: Path = PROJECT_ROOT / "data" / "conversations.db"
    # Multi-turn is off until it is measured, and it is a privacy decision as well as a quality
    # one: checkpoints persist questions and answers containing transcript excerpts to local disk.
    enable_multi_turn: bool = False

    upload_max_mb: int = 500
    allowed_audio_suffixes: str = ".mp3,.m4a,.m4b,.wav,.aiff,.aif,.flac,.ogg,.opus,.mp4"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def transcript_cache_dir(self) -> Path:
        """Where decoded transcripts are kept so a failed ingestion does not re-decode.

        Under data_dir rather than beside the uploads, because it is derived data: deleting it
        costs time and nothing else, which is not true of anything in uploads/.
        """
        return self.data_dir / "transcripts"

    @property
    def audio_suffixes(self) -> set[str]:
        return {s.strip().lower() for s in self.allowed_audio_suffixes.split(",") if s.strip()}

    @property
    def chunk_overlap_tokens(self) -> int:
        return int(self.chunk_size_tokens * self.chunk_overlap_ratio)

    @property
    def llm_model_in_use(self) -> str:
        """The model /health and the startup log should name.

        Reported from settings rather than from the client so it still names the model that *would*
        be used when the provider is unusable, and so UnavailableChatModel, which has no model of
        its own, needs no special case.
        """
        return self.openai_model if self.llm_provider == "openai" else ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
