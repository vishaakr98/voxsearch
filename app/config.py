from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="VOXSEARCH_", extra="ignore")

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 64

    # Model loading normally contacts Hugging Face to check the cache is current, which is the
    # only network traffic the service makes. Set true once models are cached to load from disk
    # only — required for a genuinely offline deployment, and faster to start.
    offline_models: bool = False

    chunk_size_tokens: int = 254
    chunk_overlap_ratio: float = 0.20
    silence_gap_seconds: float = 2.0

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
