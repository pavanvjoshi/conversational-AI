"""All settings come from environment variables (or .env). Prefix: KB_."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="KB_", extra="ignore")

    # Storage
    database_url: str = "postgresql://kb:kb@localhost:5432/kb"
    store_dir: str = "./data/store"

    # Embeddings
    embedding_provider: str = "local"  # local | azure | voyage | openai | hash
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 64

    # Reranking
    rerank_provider: str = "none"  # none | voyage
    rerank_model: str = "rerank-2.5"

    # Chat model on Azure OpenAI. The names are your Azure deployment names.
    answer_model: str = "gpt-5-mini"
    fast_model: str = "gpt-5-mini"
    reasoning_effort: str = "low"  # leave empty for models without reasoning
    contextualize: bool = False

    # Chunking, in tokens of the embedding model (estimated as chars / 4 for API models).
    # Chunks are also kept within what the embedding model can read.
    chunk_min_tokens: int = 30  # shorter sections are joined with a neighbour; 0 turns this off
    chunk_target_tokens: int = 400
    chunk_max_tokens: int = 700

    # Retrieval
    search_candidates: int = 40  # per leg (keyword, vector) before fusion
    search_top_k: int = 8
    rrf_k: int = 60
    hnsw_ef_search: int = 100

    # Agent
    agent_max_steps: int = 6
    agent_max_tokens: int = 2048
    read_document_max_chars: int = 12000

    # Access control (POC: groups come from a header / CLI flag)
    default_acl_group: str = "everyone"

    # Ingestion
    ingest_workers: int = 4

    # API keys use their standard names, without the KB_ prefix
    voyage_api_key: str | None = Field(default=None, validation_alias="VOYAGE_API_KEY")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    azure_openai_api_key: str | None = Field(default=None, validation_alias="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: str | None = Field(default=None, validation_alias="AZURE_OPENAI_ENDPOINT")
    azure_gpt_api_version: str = Field(default="2024-10-21", validation_alias="AZURE_GPT_API_VERSION")
    azure_embedding_api_version: str = Field(default="2024-02-01", validation_alias="AZURE_EMBEDDING_API_VERSION")


@lru_cache
def get_settings() -> Settings:
    return Settings()
