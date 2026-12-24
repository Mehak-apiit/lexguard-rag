from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict



BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore unrelated env variables silently
    )

    # --- App Metadata ---
    app_name: str = "LexGuard RAG — Compliance Engine"
    environment: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Storage Paths ---
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    bm25_index_dir: Path = BASE_DIR / "data" / "bm25_index"
    chroma_dir: Path = BASE_DIR / "data" / "chroma_db"
    eval_data_path: Path = BASE_DIR / "data" / "eval" / "golden_dataset.json"

    # --- LLM Provider (Free-tier friendly!) ---
    llm_provider: Literal["groq", "gemini", "ollama"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    groq_api_key: str = ""
    google_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # --- Local Embedding & Reranker Models (Zero API Cost) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Structure-Aware Legal Chunking ---
    chunk_size_tokens: int = Field(default=500, gt=50)
    chunk_overlap_tokens: int = Field(default=80, ge=0)

    # --- Retrieval, Hybrid Fusion (RRF) & Reranking ---
    dense_top_k: int = Field(default=20, ge=1)
    sparse_top_k: int = Field(default=20, ge=1)
    final_top_k: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)  # Standard constant from the RRF paper
    dense_weight: float = Field(default=1.0, ge=0.0)
    sparse_weight: float = Field(default=1.0, ge=0.0)

    # Cross-Encoder (ms-marco) outputs raw logit scores (roughly -10 to +10).
    # Anything below this threshold triggers query rewriting or safe abstention.
    min_rerank_score: float = 0.0

    # --- LangGraph Control Flow ---
    max_query_rewrites: int = Field(default=1, ge=0, le=3)

    # --- Chroma Collection Name ---
    chroma_collection_name: str = "lexguard_compliance"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is only read once."""
    return Settings()


if __name__ == "__main__":
    # Day 1 quick verification: run `python -m src.config`
    settings = get_settings()
    print(f"Loaded: {settings.app_name}")
    print(f"LLM Provider: {settings.llm_provider} ({settings.llm_model})")
    print(f"Embedding Model: {settings.embedding_model}")
    print(f"Reranker Model: {settings.reranker_model}")
    print(f"Retrieval: dense={settings.dense_top_k}, sparse={settings.sparse_top_k}, final={settings.final_top_k}, rrf_k={settings.rrf_k}")
    print(f"Raw data dir: {settings.raw_data_dir}")