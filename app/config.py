from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "musicgen-api"
    env: str = "dev"
    host: str = "0.0.0.0"
    port: int = 8000

    database_url: str = "postgresql+psycopg://postgres:postgres@db:5432/musicgen"
    redis_url: str = "redis://redis:6379/0"

    output_dir: str = "./outputs"
    temp_dir: str = "./tmp"

    default_model: str = "facebook/musicgen-medium"
    default_quality: str = "standard"
    max_duration_sec: int = 30

    allow_anonymous: bool = True
    clerk_jwks_url: str | None = None
    clerk_issuer: str | None = None

    runpod_api_key: str | None = None
    runpod_endpoint_id: str | None = None
    runpod_timeout_sec: int = 600

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def use_runpod(self) -> bool:
        return bool(self.runpod_api_key and self.runpod_endpoint_id)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
