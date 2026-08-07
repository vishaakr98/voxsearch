import os
from functools import lru_cache
from pathlib import Path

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

    # Books whose index stays resident. Each entry holds the vectors and every chunk's text —
    # roughly 2-3 MB for a 12-hour book — so an unbounded cache grows with the library rather than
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
    # a 12-hour book. The cost is coarser segments (26s average versus 4s), so a citation can start
    # playback up to ~26s before the line it refers to. Off by default: citation precision is a
    # headline feature, and this is a per-book decision, not a global one.
    whisper_batch_size: int = 0
    # What `fast=true` on an upload means. Batching is offered per book rather than set globally,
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
    # How many of a book's files are transcribed at once, and how CTranslate2 is told to divide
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

    llm_model: str = "llama3"
    llm_host: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 120.0
    llm_context_tokens: int = 8192
    # How long Ollama keeps the model resident between questions. Its default is five minutes,
    # after which a reader returning from a coffee pays a ~10s reload before the first token. -1
    # keeps it loaded; set a duration like "10m" to give the memory back on a shared machine.
    llm_keep_alive: str = "-1"
    # How long an availability answer is reused. /health is polled once a second by the readiness
    # probe and twice per Streamlit rerun, and each real probe is a round trip to Ollama.
    llm_availability_ttl_seconds: float = 10.0
    llm_answer_reserve_tokens: int = 800

    # Off by default: ablation on the Kessel fixture measured hit@1 0.75 -> 0.50 and
    # MRR 0.88 -> 0.61 with llama3 8B, at +14.4s per query. Re-enable to re-measure with a
    # different judge model or a larger corpus.
    enable_reranking: bool = False
    relevance_threshold: float = 0.4
    relevance_batch_size: int = 12
    min_relevant_chunks: int = 2
    max_requeries: int = 2
    requery_top_k_increment: int = 5

    # Off until it beats the rule-based classifier, which scores 0.92 on the eval set for free.
    enable_llm_query_analysis: bool = False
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

    upload_max_mb: int = 500
    allowed_audio_suffixes: str = ".mp3,.m4a,.m4b,.wav,.aiff,.aif,.flac,.ogg,.opus,.mp4"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def audio_suffixes(self) -> set[str]:
        return {s.strip().lower() for s in self.allowed_audio_suffixes.split(",") if s.strip()}

    @property
    def chunk_overlap_tokens(self) -> int:
        return int(self.chunk_size_tokens * self.chunk_overlap_ratio)


@lru_cache
def get_settings() -> Settings:
    return Settings()
