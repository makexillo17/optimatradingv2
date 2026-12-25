"""Esquema central de Anémona: entidades, episodios, scores, alertas e histórico propio."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "risk_reviews",
        sa.Column("review_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("cohort", sa.String(length=64), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column(
            "reviewed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("review_id"),
    )
    op.create_index(op.f("ix_risk_reviews_cohort"), "risk_reviews", ["cohort"], unique=False)
    op.create_table(
        "service_heartbeats",
        sa.Column("service", sa.String(length=32), nullable=False),
        sa.Column("beat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("failures", sa.SmallInteger(), server_default="0", nullable=False),
        sa.Column(
            "detail",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("service"),
    )
    op.create_table(
        "tracked_entities",
        sa.Column(
            "entity_id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.Column("venue", sa.String(length=32), nullable=False),
        sa.Column("address", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "candidate", "probation", "active", "decayed", "ignored", name="entity_status_enum"
            ),
            server_default="candidate",
            nullable=False,
        ),
        sa.Column("cluster_id", sa.Uuid(), nullable=True),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("promoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("decayed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "metadata_json",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("entity_id"),
        sa.UniqueConstraint("venue", "address", name="uq_venue_address"),
    )
    op.create_index("idx_entities_cluster", "tracked_entities", ["cluster_id"], unique=False)
    op.create_index(
        "idx_entities_venue_status", "tracked_entities", ["venue", "status"], unique=False
    )
    op.create_table(
        "venue_fills",
        sa.Column("fill_key", sa.String(length=64), nullable=False),
        sa.Column("venue", sa.String(length=32), nullable=False),
        sa.Column("address", sa.String(length=128), nullable=False),
        sa.Column("tx_hash", sa.String(length=128), nullable=False),
        sa.Column("market_symbol", sa.String(length=128), nullable=False),
        sa.Column("condition_id", sa.String(length=128), nullable=False),
        sa.Column("side", sa.String(length=4), nullable=False),
        sa.Column("kind", sa.String(length=8), nullable=False),
        sa.Column("price", sa.Double(), nullable=False),
        sa.Column("size", sa.Double(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("fill_key"),
    )
    op.create_index(
        "idx_fills_address_symbol_time",
        "venue_fills",
        ["address", "market_symbol", "ts"],
        unique=False,
    )
    op.create_table(
        "venue_markets",
        sa.Column("condition_id", sa.String(length=128), nullable=False),
        sa.Column("venue", sa.String(length=32), nullable=False),
        sa.Column("market_id", sa.String(length=64), nullable=False),
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("event_slug", sa.Text(), nullable=False),
        sa.Column("rules", sa.Text(), nullable=False),
        sa.Column("token_ids", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column("outcomes", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column("tick_size", sa.Double(), nullable=False),
        sa.Column("taker_fee_rate", sa.Double(), nullable=False),
        sa.Column("negative_risk_group_id", sa.String(length=128), nullable=True),
        sa.Column("end_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolution_status", sa.String(length=16), nullable=False),
        sa.Column("payouts", sa.ARRAY(sa.Double()), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("volume_usd", sa.Double(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "resolution_status IN "
            "('unresolved', 'proposed', 'challenged', 'resolved', 'cancelled')",
            name="ck_market_resolution_status",
        ),
        sa.PrimaryKeyConstraint("condition_id"),
    )
    op.create_index(
        "idx_markets_token_ids",
        "venue_markets",
        ["token_ids"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_table(
        "venue_price_spans",
        sa.Column("market_symbol", sa.String(length=128), nullable=False),
        sa.Column("start_ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end_ts", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("market_symbol"),
    )
    op.create_table(
        "venue_prices",
        sa.Column("market_symbol", sa.String(length=128), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("price", sa.Double(), nullable=False),
        sa.PrimaryKeyConstraint("market_symbol", "ts"),
    )
    op.create_table(
        "walk_forward_reports",
        sa.Column("report_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column(
            "generated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("report", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.PrimaryKeyConstraint("report_id"),
    )
    op.create_table(
        "entity_episodes",
        sa.Column(
            "episode_id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.Column("entity_id", sa.Uuid(), nullable=False),
        sa.Column("market_symbol", sa.String(length=128), nullable=False),
        sa.Column(
            "direction",
            sa.Enum("long", "short", "yes", "no", name="trade_direction_enum"),
            nullable=False,
        ),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "avg_entry_price", sa.Numeric(precision=18, scale=8, asdecimal=False), nullable=False
        ),
        sa.Column(
            "avg_exit_price", sa.Numeric(precision=18, scale=8, asdecimal=False), nullable=True
        ),
        sa.Column(
            "notional_usd", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column("fills_count", sa.Integer(), server_default="1", nullable=False),
        sa.Column("holding_seconds", sa.Integer(), nullable=True),
        sa.Column(
            "realized_pnl_usd", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=True
        ),
        sa.Column("markout_1h", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("markout_6h", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("markout_24h", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column("markout_7d", sa.Numeric(precision=10, scale=6, asdecimal=False), nullable=True),
        sa.Column(
            "is_out_of_sample", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column(
            "source_tx_hashes",
            sa.ARRAY(sa.Text()),
            server_default=sa.text("ARRAY[]::text[]"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["entity_id"], ["tracked_entities.entity_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("episode_id"),
        sa.UniqueConstraint("entity_id", "market_symbol", "opened_at", name="uq_episode_identity"),
    )
    op.create_index(
        "idx_episodes_entity_oos",
        "entity_episodes",
        ["entity_id", "is_out_of_sample"],
        unique=False,
    )
    op.create_index("idx_episodes_opened_at", "entity_episodes", ["opened_at"], unique=False)
    op.create_table(
        "entity_score_snapshots",
        sa.Column("snapshot_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("entity_id", sa.Uuid(), nullable=False),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("window_days", sa.Integer(), server_default="90", nullable=False),
        sa.Column("episodes_n", sa.Integer(), nullable=False),
        sa.Column("oos_episodes_n", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "win_rate_raw", sa.Numeric(precision=6, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column("wilson_lb", sa.Numeric(precision=6, scale=4, asdecimal=False), nullable=False),
        sa.Column(
            "profit_factor", sa.Numeric(precision=10, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column(
            "timing_zscore", sa.Numeric(precision=8, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column(
            "top_trade_share", sa.Numeric(precision=6, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column(
            "human_cadence_score", sa.Numeric(precision=6, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column(
            "composite_score", sa.Numeric(precision=8, scale=4, asdecimal=False), nullable=False
        ),
        sa.ForeignKeyConstraint(["entity_id"], ["tracked_entities.entity_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("snapshot_id"),
    )
    op.create_index(
        "idx_snapshots_entity_time",
        "entity_score_snapshots",
        ["entity_id", sa.literal_column("computed_at DESC")],
        unique=False,
    )
    op.create_table(
        "watch_alerts",
        sa.Column(
            "alert_id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.Column("idempotency_key", sa.String(length=64), nullable=False),
        sa.Column("entity_id", sa.Uuid(), nullable=False),
        sa.Column(
            "detected_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "action",
            sa.Enum("open", "add", "trim", "close", name="alert_action_enum"),
            nullable=False,
        ),
        sa.Column("market_symbol", sa.String(length=128), nullable=False),
        sa.Column(
            "direction",
            sa.Enum("long", "short", "yes", "no", name="trade_direction_enum"),
            nullable=False,
        ),
        sa.Column(
            "notional_usd", sa.Numeric(precision=18, scale=4, asdecimal=False), nullable=False
        ),
        sa.Column(
            "trigger_price", sa.Numeric(precision=18, scale=8, asdecimal=False), nullable=False
        ),
        sa.Column("optima_context", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("ai_audit", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "risk_decision",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "severity",
            sa.Enum("log", "notify", name="alert_severity_enum"),
            server_default="log",
            nullable=False,
        ),
        sa.Column("delivered", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["entity_id"], ["tracked_entities.entity_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("alert_id"),
        sa.UniqueConstraint("idempotency_key", name="uq_alert_idempotency_key"),
    )
    op.create_index(
        "idx_alerts_detected_at",
        "watch_alerts",
        [sa.literal_column("detected_at DESC")],
        unique=False,
    )
    op.create_index("idx_alerts_severity", "watch_alerts", ["severity"], unique=False)


def downgrade() -> None:
    op.drop_index("idx_alerts_severity", table_name="watch_alerts")
    op.drop_index("idx_alerts_detected_at", table_name="watch_alerts")
    op.drop_table("watch_alerts")
    op.drop_index("idx_snapshots_entity_time", table_name="entity_score_snapshots")
    op.drop_table("entity_score_snapshots")
    op.drop_index("idx_episodes_opened_at", table_name="entity_episodes")
    op.drop_index("idx_episodes_entity_oos", table_name="entity_episodes")
    op.drop_table("entity_episodes")
    op.drop_table("walk_forward_reports")
    op.drop_table("venue_prices")
    op.drop_table("venue_price_spans")
    op.drop_index("idx_markets_token_ids", table_name="venue_markets", postgresql_using="gin")
    op.drop_table("venue_markets")
    op.drop_index("idx_fills_address_symbol_time", table_name="venue_fills")
    op.drop_table("venue_fills")
    op.drop_index("idx_entities_venue_status", table_name="tracked_entities")
    op.drop_index("idx_entities_cluster", table_name="tracked_entities")
    op.drop_table("tracked_entities")
    op.drop_table("service_heartbeats")
    op.drop_index(op.f("ix_risk_reviews_cohort"), table_name="risk_reviews")
    op.drop_table("risk_reviews")
    for name in (
        "alert_severity_enum",
        "alert_action_enum",
        "trade_direction_enum",
        "entity_status_enum",
    ):
        op.execute(f"DROP TYPE IF EXISTS {name}")
