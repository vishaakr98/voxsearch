from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="VOXSEARCH_", extra="ignore")

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 64

    chunk_size_tokens: int = 254
    chunk_overlap_ratio: float = 0.20
    silence_gap_seconds: float = 2.0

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

    @property
    def chunk_overlap_tokens(self) -> int:
        return int(self.chunk_size_tokens * self.chunk_overlap_ratio)


@lru_cache
def get_settings() -> Settings:
    return Settings()
