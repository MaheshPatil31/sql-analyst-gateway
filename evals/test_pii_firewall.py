"""Tests for Column-Level PII Firewall (AST blocking, schema hiding, and row masking)."""

import json

import pytest

from agent.semantic_layer import parse_semantic_layer
from mcp_server import server
from mcp_server.server import (
    UnsafeQuery,
    describe_table,
    mask_pii_value,
    run_query,
    sanitize_result_rows,
    schema_resource,
    validate,
)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT email FROM shop.customers",
        "SELECT c.id, c.email FROM shop.customers c",
        "SELECT id, name FROM shop.customers WHERE phone = '555-0100'",
        "SELECT id FROM shop.orders WHERE password_hash = 'abc'",
        "SELECT ssn FROM shop.customers",
        "SELECT api_key FROM shop.orders",
        "SELECT * FROM shop.customers",
        "SELECT c.* FROM shop.customers c JOIN shop.orders o ON o.customer_id = c.id",
    ],
)
def test_ast_blocks_pii_columns_and_select_star_on_pii_tables(sql):
    with pytest.raises(UnsafeQuery, match="PII"):
        validate(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM shop.customers",
        "SELECT id, name, country FROM shop.customers",
        "SELECT * FROM shop.orders",
        "SELECT c.id, c.name, COUNT(*) FROM shop.customers c GROUP BY c.id, c.name",
    ],
)
def test_ast_allows_count_star_and_safe_columns(sql):
    cleaned = validate(sql)
    assert cleaned


def test_mask_pii_value_strategies():
    assert mask_pii_value("alice@acme.com", "email") == "a***@acme.com"
    assert mask_pii_value("not-an-email", "email") == "***@***"
    assert mask_pii_value("555-019-4821", "last4") == "***4821"
    assert mask_pii_value("1234", "last4") == "***"
    hashed = mask_pii_value("secret-val", "hash")
    assert hashed.startswith("sha256:") and len(hashed) == len("sha256:") + 10
    assert mask_pii_value("123 Main St", "redact") == "***REDACTED***"
    assert mask_pii_value(None, "email") is None


def test_schema_and_describe_hide_blocked_and_tag_masked_columns(monkeypatch):
    server.clear_caches()

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        if "is_nullable" in query:
            return ["column_name", "data_type", "is_nullable"], [
                ("id", "integer", "NO"),
                ("name", "text", "NO"),
                ("email", "text", "YES"),
                ("phone", "text", "YES"),
                ("ip_address", "text", "YES"),
            ]
        return ["table_name", "column_name", "data_type"], [
            ("customers", "id", "integer"),
            ("customers", "name", "text"),
            ("customers", "email", "text"),
            ("customers", "ip_address", "text"),
        ]

    monkeypatch.setattr(server, "_fetch", fake_fetch)

    desc = json.loads(describe_table("customers"))
    col_names = [d["column"] for d in desc]
    assert col_names == ["id", "name", "ip_address"]
    assert desc[-1].get("masked") is True

    schema_txt = schema_resource()
    assert "email" not in schema_txt
    assert "ip_address text [masked]" in schema_txt


def test_run_query_masks_pii_columns_and_reports_metadata(monkeypatch):
    server.clear_caches()

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        return ["id", "ip_address", "mobile"], [(1, "192.168.1.45", "555-019-9988")]

    monkeypatch.setattr(server, "_fetch", fake_fetch)

    out = json.loads(run_query("SELECT id, ip_address, mobile FROM shop.customers"))
    assert out["rows"] == [[1, "***1.45", "***9988"]]
    assert out["pii_masked_columns"] == ["ip_address", "mobile"]


def test_sanitize_result_rows_belt_and_suspenders_strips_blocked_columns():
    layer = parse_semantic_layer(
        {
            "schema": "billing",
            "entities": {"accounts": {"table": "accounts", "alias": "a"}},
            "pii": {
                "blocked_columns": {"accounts": ["ssn"]},
                "masked_columns": {"accounts": {"owner_email": "email"}},
            },
        }
    )
    rows, masked_cols = sanitize_result_rows(
        ["id", "ssn", "owner_email"],
        [(10, "123-45-6789", "ceo@startup.io")],
        pii=layer.pii,
        tables={"accounts"},
    )
    assert rows == [[10, "[BLOCKED]", "c***@startup.io"]]
    assert masked_cols == ["ssn", "owner_email"]
