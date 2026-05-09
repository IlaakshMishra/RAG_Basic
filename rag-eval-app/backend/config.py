"""Application configuration loaded from environment variables.

All secrets and tunable values live here. The app fails loudly on startup
if any required variable is missing, which is the desired behaviour for a
production-style template.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[
            PROJECT_ROOT / ".env",
            PROJECT_ROOT.parent / ".env",
        ],
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    OPENAI_API_KEY: str = Field(..., description="OpenAI key for chat + grading")
    OPENAI_CHAT_MODEL: str = Field("gpt-4o", description="Generation model")
    OPENAI_GRADER_MODEL: str = Field(
        "gpt-4o-mini",
        description="Cheap model for relevance grading; gpt-4o also works",
    )

    PINECONE_API_KEY: str = Field(..., description="Pinecone serverless key")
    PINECONE_INDEX_NAME: str = Field("rag-eval-index")
    PINECONE_CLOUD: str = Field("aws")
    PINECONE_REGION: str = Field("us-east-1")

    HUGGINGFACE_MODEL: str = Field("BAAI/bge-small-en-v1.5")
    EMBEDDING_DIMENSION: int = Field(384)

    APP_HOST: str = Field("0.0.0.0")
    APP_PORT: int = Field(8000)
    CORS_ORIGINS: str = Field("http://localhost:5173")

    CHUNK_SIZE: int = Field(512)
    CHUNK_OVERLAP: int = Field(64)
    RETRIEVAL_TOP_K: int = Field(5)
    HISTORY_WINDOW: int = Field(5)

    @field_validator("CORS_ORIGINS")
    @classmethod
    def _strip_origins(cls, v: str) -> str:
        return v.strip()

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
