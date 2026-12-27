"""Tests for the 1-command semantic_layer.yaml scaffolder CLI (agent/scaffold.py)."""

import yaml

from agent import scaffold
from agent.router import route_question
from agent.scaffold import (
    ColumnInfo,
    ForeignKeyInfo,
    SchemaSnapshot,
    TableInfo,
    build_semantic_layer_dict,
    classify_pii_column,
    render_semantic_layer_yaml,
)
from agent.semantic_layer import parse_semantic_layer
from mcp_server.server import UnsafeQuery, validate


def _sample_saas_snapshot() -> SchemaSnapshot:
    return SchemaSnapshot(
        schema="billing",
        tables=(
            TableInfo(
                name="accounts",
                columns=(
                    ColumnInfo("id", "integer", False, is_primary_key=True),
                    ColumnInfo("name", "text", False),
                    ColumnInfo(
                        "plan",
                        "text",
                        False,
                        distinct_values=("starter", "pro", "enterprise"),
                    ),
                    ColumnInfo("owner_email", "text", True),
                    ColumnInfo("api_key", "text", True),
                    ColumnInfo("created_at", "timestamp with time zone", False),
                ),
            ),
            TableInfo(
                name="subscriptions",
                columns=(
                    ColumnInfo("id", "integer", False, is_primary_key=True),
                    ColumnInfo("account_id", "integer", False),
                    ColumnInfo(
                        "status",
                        "text",
                        False,
                        distinct_values=("active", "canceled", "trialing"),
                    ),
                    ColumnInfo("mrr_amount", "numeric", False),
                    ColumnInfo("started_at", "date", False),
                ),
            ),
            TableInfo(
                name="invoices",
                columns=(
                    ColumnInfo("id", "integer", False, is_primary_key=True),
                    ColumnInfo("subscription_id", "integer", False),
                    ColumnInfo("total_amount", "numeric", False),
                    ColumnInfo("paid_at", "timestamp without time zone", True),
                ),
            ),
        ),
        foreign_keys=(
            ForeignKeyInfo("subscriptions", "account_id", "accounts", "id"),
            ForeignKeyInfo("invoices", "subscription_id", "subscriptions", "id"),
        ),
    )


def test_classify_pii_column_heuristics():
    assert classify_pii_column("password_hash") == ("blocked", None)
    assert classify_pii_column("customer_ssn") == ("blocked", None)
    assert classify_pii_column("stripe_api_key") == ("blocked", None)
    assert classify_pii_column("owner_email") == ("masked", "email")
    assert classify_pii_column("phone_number") == ("masked", "last4")
    assert classify_pii_column("ip_address") == ("masked", "last4")
    assert classify_pii_column("street_address") == ("masked", "redact")
    assert classify_pii_column("mrr_amount") == (None, None)


def test_scaffold_generates_valid_semantic_layer_joins_metrics_and_pii():
    snap = _sample_saas_snapshot()
    data = build_semantic_layer_dict(snap)
    layer = parse_semantic_layer(data)

    assert layer.schema == "billing"
    assert set(layer.entities) == {"accounts", "subscriptions", "invoices"}
    assert len(layer.joins) == 2
    assert "plan" in layer.dimensions
    assert "status" in layer.dimensions
    assert set(layer.dimensions["plan"].allowed_values) == {"starter", "pro", "enterprise"}
    assert "mrr_amount" in layer.metrics
    assert "total_amount" in layer.metrics

    # PII auto-detection
    assert "api_key" in layer.pii.blocked_for("accounts")
    assert layer.pii.masked_for("accounts").get("owner_email") == "email"

    # Tier-0 router works immediately on the auto-scaffolded SaaS schema!
    decision = route_question("How many accounts are there?", layer=layer)
    assert decision is not None
    assert "billing.accounts" in decision.sql

    grouped = route_question("Count subscriptions by status", layer=layer)
    assert grouped is not None
    assert "GROUP BY status" in grouped.sql

    # MCP PII firewall enforces the auto-scaffolded PII rules!
    import pytest

    with pytest.raises(UnsafeQuery, match="PII"):
        validate("SELECT api_key FROM billing.accounts", allowed_schema="billing", layer=layer)
    with pytest.raises(UnsafeQuery, match="PII"):
        validate("SELECT * FROM billing.accounts", allowed_schema="billing", layer=layer)


def test_scaffold_cli_writes_validated_yaml_file(tmp_path, monkeypatch):
    snap = _sample_saas_snapshot()
    monkeypatch.setattr(scaffold, "introspect_postgres_schema", lambda *a, **kw: snap)

    out_file = tmp_path / "billing_layer.yaml"
    rc = scaffold.main(
        [
            "--schema",
            "billing",
            "--database-url",
            "postgresql://readonly:pw@localhost:5432/db",
            "--sample-values",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    loaded = yaml.safe_load(out_file.read_text(encoding="utf-8"))
    parsed = parse_semantic_layer(loaded)
    assert parsed.schema == "billing"

    rendered = render_semantic_layer_yaml(snap)
    assert "Auto-generated Semantic Layer for Postgres schema `billing`" in rendered


def test_scaffold_cli_requires_database_url(monkeypatch):
    monkeypatch.delenv("ANALYST_DATABASE_URL", raising=False)
    monkeypatch.delenv("ADMIN_DATABASE_URL", raising=False)
    rc = scaffold.main(["--schema", "shop", "--database-url", ""])
    assert rc == 1
