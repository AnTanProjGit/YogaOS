from functools import lru_cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "YogaOS API"
    environment: str = "development"
    api_v1_prefix: str = "/api/v1"
    database_url: str = "postgresql+asyncpg://yogaos:yogaos@127.0.0.1:55432/yogaos"
    jwt_secret_key: str = "change-me-in-development"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 30
    voice_model_path: Path = Path("models/vosk-model-small-ru-0.22")
    ollama_url: AnyHttpUrl | None = None
    embedding_url: AnyHttpUrl | None = None
    max_bot_token: SecretStr | None = None
    max_webhook_secret: SecretStr | None = None
    max_bot_handle: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_]{3,64}$")
    max_ca_file: Path | None = None

    @property
    def vector_provider_url(self) -> AnyHttpUrl | None:
        return self.embedding_url or self.ollama_url

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
