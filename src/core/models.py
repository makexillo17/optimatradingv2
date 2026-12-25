"""Tablas gestionadas por Alembic."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar
from uuid import UUID

from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    Enum,
    ForeignKey,
    Index,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB,
        list[str]: ARRAY(Text),
    }


EntityStatus = Enum(
    "candidate", "probation", "active", "decayed", "ignored", name="entity_status_enum"
)
TradeDirection = Enum("long", "short", "yes", "no", name="trade_direction_enum")
AlertAction = Enum("open", "add", "trim", "close", name="alert_action_enum")
AlertSeverity = Enum("log", "notify", name="alert_severity_enum")

NOW = func.now()
NEW_UUID = text("gen_random_uuid()")


def number(precision: int, scale: int) -> Numeric[float]:
    return Numeric(precision, scale, asdecimal=False)


class AIAuditLog(Base):
    __tablename__ = "ai_audit_logs"
    __table_args__ = (Index("idx_ai_audit_created_at", "created_at"),)

    log_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[UUID]
    prompt_version: Mapped[str] = mapped_column(String(32))
    model_name: Mapped[str] = mapped_column(String(64))
    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    estimated_cost_usd: Mapped[float] = mapped_column(number(8, 5))
    latency_ms: Mapped[int]
    response_json: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=NOW)


class TrackedEntity(Base):
    __tablename__ = "tracked_entities"
    __table_args__ = (
        UniqueConstraint("venue", "address", name="uq_venue_address"),
        Index("idx_entities_venue_status", "venue", "status"),
        Index("idx_entities_cluster", "cluster_id"),
    )

    entity_id: Mapped[UUID] = mapped_column(primary_key=True, server_default=NEW_UUID)
    venue: Mapped[str] = mapped_column(String(32))
    address: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(EntityStatus, server_default="candidate")
    cluster_id: Mapped[UUID | None]
    first_seen_at: Mapped[datetime]
    promoted_at: Mapped[datetime | None]
    decayed_at: Mapped[datetime | None]
    last_activity_at: Mapped[datetime]
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(server_default=NOW)


def entity_key() -> Mapped[UUID]:
    return mapped_column(ForeignKey("tracked_entities.entity_id", ondelete="CASCADE"))


class EntityEpisode(Base):
    __tablename__ = "entity_episodes"
    __table_args__ = (
        Index("idx_episodes_entity_oos", "entity_id", "is_out_of_sample"),
        Index("idx_episodes_opened_at", "opened_at"),
        # Permite recalcular el lote sin duplicar episodios ni cambiar su identificador.
        UniqueConstraint("entity_id", "market_symbol", "opened_at", name="uq_episode_identity"),
    )

    episode_id: Mapped[UUID] = mapped_column(primary_key=True, server_default=NEW_UUID)
    entity_id: Mapped[UUID] = entity_key()
    market_symbol: Mapped[str] = mapped_column(String(128))
    direction: Mapped[str] = mapped_column(TradeDirection)
    opened_at: Mapped[datetime]
    closed_at: Mapped[datetime | None]
    avg_entry_price: Mapped[float] = mapped_column(number(18, 8))
    avg_exit_price: Mapped[float | None] = mapped_column(number(18, 8))
    notional_usd: Mapped[float] = mapped_column(number(18, 4))
    fills_count: Mapped[int] = mapped_column(server_default="1")
    holding_seconds: Mapped[int | None]
    realized_pnl_usd: Mapped[float | None] = mapped_column(number(18, 4))
    markout_1h: Mapped[float | None] = mapped_column(number(10, 6))
    markout_6h: Mapped[float | None] = mapped_column(number(10, 6))
    markout_24h: Mapped[float | None] = mapped_column(number(10, 6))
    markout_7d: Mapped[float | None] = mapped_column(number(10, 6))
    is_out_of_sample: Mapped[bool] = mapped_column(server_default=text("false"))
    source_tx_hashes: Mapped[list[str] | None] = mapped_column(
        ARRAY(Text), server_default=text("ARRAY[]::text[]")
    )
    created_at: Mapped[datetime] = mapped_column(server_default=NOW)


class EntityScoreSnapshot(Base):
    __tablename__ = "entity_score_snapshots"
    __table_args__ = (Index("idx_snapshots_entity_time", "entity_id", text("computed_at DESC")),)

    snapshot_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    entity_id: Mapped[UUID] = entity_key()
    computed_at: Mapped[datetime] = mapped_column(server_default=NOW)
    window_days: Mapped[int] = mapped_column(server_default="90")
    episodes_n: Mapped[int]
    oos_episodes_n: Mapped[int] = mapped_column(server_default="0")
    win_rate_raw: Mapped[float] = mapped_column(number(6, 4))
    wilson_lb: Mapped[float] = mapped_column(number(6, 4))
    profit_factor: Mapped[float] = mapped_column(number(10, 4))
    timing_zscore: Mapped[float] = mapped_column(number(8, 4))
    top_trade_share: Mapped[float] = mapped_column(number(6, 4))
    human_cadence_score: Mapped[float] = mapped_column(number(6, 4))
    composite_score: Mapped[float] = mapped_column(number(8, 4))


class WatchAlert(Base):
    __tablename__ = "watch_alerts"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_alert_idempotency_key"),
        Index("idx_alerts_detected_at", text("detected_at DESC")),
        Index("idx_alerts_severity", "severity"),
    )

    alert_id: Mapped[UUID] = mapped_column(primary_key=True, server_default=NEW_UUID)
    idempotency_key: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[UUID] = entity_key()
    detected_at: Mapped[datetime] = mapped_column(server_default=NOW)
    action: Mapped[str] = mapped_column(AlertAction)
    market_symbol: Mapped[str] = mapped_column(String(128))
    direction: Mapped[str] = mapped_column(TradeDirection)
    notional_usd: Mapped[float] = mapped_column(number(18, 4))
    trigger_price: Mapped[float] = mapped_column(number(18, 8))
    optima_context: Mapped[dict[str, Any]]
    ai_audit: Mapped[dict[str, Any]]
    risk_decision: Mapped[dict[str, Any]] = mapped_column(server_default=text("'{}'::jsonb"))
    severity: Mapped[str] = mapped_column(AlertSeverity, server_default="log")
    delivered: Mapped[bool] = mapped_column(server_default=text("false"))
    delivered_at: Mapped[datetime | None]


# --- Histórico propio del venue --------------------------------------------------------------


class VenueMarket(Base):
    __tablename__ = "venue_markets"
    __table_args__ = (
        CheckConstraint(
            "resolution_status IN "
            "('unresolved', 'proposed', 'challenged', 'resolved', 'cancelled')",
            name="ck_market_resolution_status",
        ),
        Index("idx_markets_token_ids", "token_ids", postgresql_using="gin"),
    )

    condition_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    venue: Mapped[str] = mapped_column(String(32))
    market_id: Mapped[str] = mapped_column(String(64))
    event_id: Mapped[str] = mapped_column(String(64))
    question: Mapped[str] = mapped_column(Text)
    slug: Mapped[str] = mapped_column(Text)
    event_slug: Mapped[str] = mapped_column(Text)
    rules: Mapped[str] = mapped_column(Text)
    token_ids: Mapped[list[str]]
    outcomes: Mapped[list[str]]
    tick_size: Mapped[float] = mapped_column(Double)
    taker_fee_rate: Mapped[float] = mapped_column(Double)
    negative_risk_group_id: Mapped[str | None] = mapped_column(String(128))
    end_time: Mapped[datetime | None]
    resolution_status: Mapped[str] = mapped_column(String(16))
    payouts: Mapped[list[float] | None] = mapped_column(ARRAY(Double))
    resolved_at: Mapped[datetime | None]
    volume_usd: Mapped[float] = mapped_column(Double)
    updated_at: Mapped[datetime] = mapped_column(server_default=NOW)


class VenueFill(Base):
    __tablename__ = "venue_fills"
    __table_args__ = (Index("idx_fills_address_symbol_time", "address", "market_symbol", "ts"),)

    fill_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    venue: Mapped[str] = mapped_column(String(32))
    address: Mapped[str] = mapped_column(String(128))
    tx_hash: Mapped[str] = mapped_column(String(128))
    market_symbol: Mapped[str] = mapped_column(String(128))
    condition_id: Mapped[str] = mapped_column(String(128))
    side: Mapped[str] = mapped_column(String(4))
    kind: Mapped[str] = mapped_column(String(8))
    price: Mapped[float] = mapped_column(Double)
    size: Mapped[float] = mapped_column(Double)
    ts: Mapped[datetime]


class VenuePrice(Base):
    __tablename__ = "venue_prices"

    market_symbol: Mapped[str] = mapped_column(String(128), primary_key=True)
    ts: Mapped[datetime] = mapped_column(primary_key=True)
    price: Mapped[float] = mapped_column(Double)


class VenuePriceSpan(Base):
    """Intervalo ya descargado por instrumento, para no volver a pedirlo."""

    __tablename__ = "venue_price_spans"

    market_symbol: Mapped[str] = mapped_column(String(128), primary_key=True)
    start_ts: Mapped[datetime]
    end_ts: Mapped[datetime]


class RiskReview(Base):
    """Revisión humana que reanuda una cohorte pausada por drawdown."""

    __tablename__ = "risk_reviews"

    review_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    cohort: Mapped[str] = mapped_column(String(64), index=True)
    note: Mapped[str] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(server_default=NOW)


class WalkForwardReport(Base):
    __tablename__ = "walk_forward_reports"

    report_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    generated_at: Mapped[datetime] = mapped_column(server_default=NOW)
    report: Mapped[dict[str, Any]]


class ServiceHeartbeat(Base):
    """Última señal de vida del worker y del cron, para comprobar su estado desde la API."""

    __tablename__ = "service_heartbeats"

    service: Mapped[str] = mapped_column(String(32), primary_key=True)
    beat_at: Mapped[datetime]
    started_at: Mapped[datetime]
    failures: Mapped[int] = mapped_column(SmallInteger, server_default="0")
    detail: Mapped[dict[str, Any]] = mapped_column(server_default=text("'{}'::jsonb"))
