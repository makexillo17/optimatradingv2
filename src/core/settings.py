"""Configuración validada. Es la única fuente de secretos, límites e IDs de modelos."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    app_env: Literal["local", "test", "staging", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # El sistema no enruta órdenes. El tipo impide configurar otro modo.
    trading_mode: Literal["paper"] = "paper"

    database_url: SecretStr | None = None
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_pool_recycle: int = Field(default=1800, ge=1)

    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    http_connect_timeout: float = Field(default=5.0, gt=0)
    http_read_timeout: float = Field(default=15.0, gt=0)
    http_max_attempts: int = Field(default=5, ge=1, le=5)

    ai_provider: Literal["anthropic"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    ai_model_fast: str | None = None
    ai_model_reasoning: str | None = None
    ai_max_daily_usd: float = Field(default=0.0, ge=0)
    ai_timeout_seconds: float = Field(default=15.0, gt=0)
    ai_min_notional_usd: float = Field(default=5_000.0, ge=0)
    ai_reasoning_fallback: bool = True
    # Tarifas del proveedor, para estimar el gasto. Obligatorias junto a cada modelo.
    ai_fast_input_usd_per_mtok: float = Field(default=0.0, ge=0)
    ai_fast_output_usd_per_mtok: float = Field(default=0.0, ge=0)
    ai_reasoning_input_usd_per_mtok: float = Field(default=0.0, ge=0)
    ai_reasoning_output_usd_per_mtok: float = Field(default=0.0, ge=0)

    anemona_discovery_min_usd: float = Field(default=2_000.0, ge=50)
    anemona_max_new_candidates: int = Field(default=40, ge=0)
    anemona_max_entities_per_run: int = Field(default=400, ge=1)
    anemona_ignored_addresses: Annotated[list[str], NoDecode] = Field(default_factory=list)
    anemona_poll_seconds: float = Field(default=15.0, ge=5)
    anemona_reload_seconds: float = Field(default=300.0, gt=0)
    anemona_cohort_capital_usd: float = Field(default=10_000.0, gt=0)

    # Canales opcionales de alerta. Las URLs y el token son secretos.
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: SecretStr | None = None
    alert_webhook_url: SecretStr | None = None

    @model_validator(mode="after")
    def _models_need_prices(self) -> Self:
        """Sin tarifas el gasto estimado sería cero y el límite diario no actuaría."""
        for model, prices in (
            (
                self.ai_model_fast,
                (self.ai_fast_input_usd_per_mtok, self.ai_fast_output_usd_per_mtok),
            ),
            (
                self.ai_model_reasoning,
                (self.ai_reasoning_input_usd_per_mtok, self.ai_reasoning_output_usd_per_mtok),
            ),
        ):
            if model and not all(prices):
                raise ValueError("cada AI_MODEL_* necesita sus tarifas *_USD_PER_MTOK")
        return self

    @field_validator("anemona_ignored_addresses", mode="before")
    @classmethod
    def _split_addresses(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().lower() for item in value.split(",") if item.strip()]
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard(cls, value: list[str]) -> list[str]:
        if "*" in value:
            raise ValueError("CORS_ORIGINS no admite '*': enumere los orígenes exactos")
        return value

    @property
    def async_database_url(self) -> str | None:
        """URL con el driver asyncpg, aceptando los esquemas habituales de los PaaS."""
        if self.database_url is None:
            return None
        url = self.database_url.get_secret_value()
        for prefix in ("postgresql+asyncpg://", "postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+asyncpg://" + url[len(prefix) :]
        raise ValueError("DATABASE_URL debe ser una URL de PostgreSQL")


@lru_cache
def get_settings() -> Settings:
    return Settings()
