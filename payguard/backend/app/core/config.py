from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: .../payguard
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "PayGuard AI"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Security
    JWT_SECRET_KEY: str = "dev-only-change-me-in-production-payguard-ai-secret-key"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 480
    AUTH_REQUIRED: bool = False
    RATE_LIMIT_PER_MINUTE: int = 120

    # Database
    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'payguard.db').as_posix()}"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "payguard_neo4j_password"
    NEO4J_DATABASE: str = "neo4j"

    # Gemini
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # RAG
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_TOP_K: int = 4

    # ML
    MODEL_DIR: str = str(PROJECT_ROOT / "models")
    DATA_DIR: str = str(PROJECT_ROOT / "data")
    ACTIVE_MODEL_NAME: str = "xgboost"
    DEFAULT_THRESHOLD: float = 0.50

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    @property
    def model_dir_path(self) -> Path:
        p = Path(self.MODEL_DIR)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def data_dir_path(self) -> Path:
        p = Path(self.DATA_DIR)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
