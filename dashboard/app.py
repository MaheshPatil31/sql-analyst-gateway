"""Streamlit dashboard for SQL Analyst Gateway: Ask AI, caching, accuracy, and drift."""

import html
import json
import os
import sys
import uuid
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st
from dotenv import load_dotenv

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from agent.charts import infer_chart_spec as _infer_chart_spec_raw
from gateway.client import format_gateway_error, post_gateway_with_retry
from gateway.pricing import estimate_cost

load_dotenv()


def _get_secret(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val:
        return val
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None:
            return str(secret_val)
    except Exception:  # noqa: BLE001 - st.secrets unavailable without secrets.toml
        return default
    return default


DB_URL = _get_secret(
    "ADMIN_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/analyst_db"
)
GATEWAY_URL = _get_secret("GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
GATEWAY_API_KEY = _get_secret("GATEWAY_API_KEY", "")

_STATUS_LABELS = {
    "direct": "Direct DB (0 LLM)",
    "miss": "Miss (Live LLM)",
    "exact": "Exact Cache ($0)",
    "semantic": "Semantic Cache ($0)",
}
_STATUS_COLORS = {
    "Direct DB (0 LLM)": "#8B5CF6",
    "Miss (Live LLM)": "#64748B",
    "Exact Cache ($0)": "#10B981",
    "Semantic Cache ($0)": "#06B6D4",
}
_VERDICT_COLORS = {
    "equivalent": "#10B981",
    "minor_diff": "#F59E0B",
    "drift": "#F43F5E",
}
_CACHE_MODE_COLORS = {
    "off": "#64748B",
    "on": "#10B981",
}

_PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}

_ICON_SHIELD = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
)
_ICON_DOLLAR = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<line x1="12" y1="1" x2="12" y2="23"/>'
    '<path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>'
)
_ICON_BOLT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
)
_ICON_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
    '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
)
_ICON_ACTIVITY = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
)
_ICON_ALERT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86'
    'a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)
_BRAND_LOGO = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="gwGrad" x1="0" y1="0" x2="24" y2="24" '
    'gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#A78BFA"/>'
    '<stop offset="55%" stop-color="#22D3EE"/>'
    '<stop offset="100%" stop-color="#34D399"/>'
    "</linearGradient></defs>"
    '<rect x="2.5" y="2.5" width="19" height="19" rx="5.5" '
    'stroke="url(#gwGrad)" stroke-width="1.8" fill="rgba(139,92,246,0.12)"/>'
    '<path d="M7.5 9.5C7.5 8.12 9.51 7 12 7C14.49 7 16.5 8.12 16.5 9.5'
    'C16.5 10.88 14.49 12 12 12C9.51 12 7.5 10.88 7.5 9.5Z" '
    'stroke="url(#gwGrad)" stroke-width="1.6"/>'
    '<path d="M7.5 9.5V14.5C7.5 15.88 9.51 17 12 17C14.49 17 16.5 15.88 16.5 14.5V9.5" '
    'stroke="url(#gwGrad)" stroke-width="1.6" stroke-linecap="round"/>'
    "</svg>"
)

_GLOSSARY_ITEMS = [
    (
        "#8B5CF6",
        "Direct DB (0 LLM)",
        "Simple question answered straight from Postgres without calling Gemini ($0).",
    ),
    ("#64748B", "Miss", "Called Gemini live (costs money)."),
    ("#10B981", "Exact hit", "Identical prompt served from cache ($0)."),
    ("#06B6D4", "Semantic hit", "Similar phrasing matched via vector similarity ($0)."),
    (
        "#22D3EE",
        "Question Cache hit",
        "Paraphrase skipped all LLM steps and re-ran SQL live ($0).",
    ),
    ("#38BDF8", "Typical (p50)", "Half of calls finish faster than this."),
    ("#94A3B8", "Slowest 5% (p95)", "Tail latency for slow calls."),
    (
        "#A78BFA",
        "Judge score",
        "0.0-1.0 agreement between cached and fresh Gemini replies (1.0 = identical).",
    ),
]


def _inject_custom_css() -> None:
    """Inject refined Obsidian Telemetry styling (Linear x Vercel x Langfuse aesthetic)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #070B14;
            --bg-surface: rgba(15, 23, 42, 0.64);
            --bg-surface-strong: rgba(15, 23, 42, 0.88);
            --bg-hover: rgba(30, 41, 59, 0.72);
            --border-hairline: rgba(148, 163, 184, 0.14);
            --border-strong: rgba(148, 163, 184, 0.24);
            --text-primary: #F8FAFC;
            --text-secondary: #94A3B8;
            --text-muted: #64748B;
            --violet: #8B5CF6;
            --cyan: #06B6D4;
            --emerald: #10B981;
            --amber: #F59E0B;
            --rose: #F43F5E;
            --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-sans);
            color: var(--text-primary);
        }

        /* Ambient Obsidian Canvas */
        .stApp, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse 65% 42% at 10% -5%, rgba(139, 92, 246, 0.16), transparent 60%),
                radial-gradient(ellipse 55% 38% at 92% 0%, rgba(6, 182, 212, 0.12), transparent 55%),
                linear-gradient(180deg, #070B14 0%, #090E1A 55%, #070B14 100%);
            background-attachment: fixed;
        }

        /* Keep sidebar toggle accessible while making top chrome sleek & transparent */
        [data-testid="stHeader"] {
            background: transparent !important;
            border-bottom: none !important;
        }
        #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] {
            visibility: hidden;
            height: 0;
        }
        .block-container {
            padding-top: 2.1rem !important;
            padding-bottom: 3rem !important;
            max-width: 1380px;
        }

        /* Sidebar Surface */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0A101E 0%, #070B14 100%) !important;
            border-right: 1px solid var(--border-hairline);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }

        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 6px 2px 14px 2px;
            margin-bottom: 6px;
            border-bottom: 1px solid var(--border-hairline);
        }
        .sidebar-brand-title {
            font-size: 0.94rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            line-height: 1.2;
        }
        .sidebar-brand-sub {
            font-size: 0.72rem;
            color: var(--text-muted);
            font-family: var(--font-mono);
        }
        .sidebar-sync-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            width: 100%;
            justify-content: center;
            margin-top: 8px;
            padding: 6px 10px;
            border-radius: 8px;
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.22);
            color: #6EE7B7;
            font-size: 0.72rem;
            font-family: var(--font-mono);
            letter-spacing: 0.02em;
        }
        .sidebar-section-label {
            font-size: 0.70rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
            margin: 18px 0 10px 2px;
        }
        .glossary-card {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.10);
            border-radius: 10px;
            padding: 9px 11px;
            margin-bottom: 7px;
            transition: border-color 0.18s ease, background 0.18s ease;
        }
        .glossary-card:hover {
            border-color: rgba(139, 92, 246, 0.30);
            background: rgba(30, 41, 59, 0.55);
        }
        .glossary-head {
            display: flex;
            align-items: center;
            gap: 7px;
            font-size: 0.79rem;
            font-weight: 600;
            color: #E2E8F0;
            margin-bottom: 3px;
        }
        .glossary-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .glossary-desc {
            font-size: 0.74rem;
            line-height: 1.42;
            color: var(--text-secondary);
        }

        /* Hero Header */
        .hero-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 16px;
            margin-bottom: 18px;
        }
        .hero-title-group {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .hero-logo-box {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.22), rgba(6, 182, 212, 0.16));
            border: 1px solid rgba(139, 92, 246, 0.38);
            box-shadow: 0 0 24px rgba(139, 92, 246, 0.18);
            flex-shrink: 0;
        }
        .hero-title {
            font-size: 1.72rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0;
            color: #F8FAFC;
        }
        .hero-title span {
            background: linear-gradient(90deg, #C4B5FD 0%, #67E8F9 55%, #6EE7B7 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }
        .hero-subtitle {
            font-size: 0.88rem;
            color: var(--text-secondary);
            margin-top: 3px;
        }
        .live-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 13px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            font-family: var(--font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            color: #CBD5E1;
            letter-spacing: 0.04em;
            backdrop-filter: blur(12px);
        }
        .pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--emerald);
            box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
            animation: gwPulse 2.2s infinite;
            flex-shrink: 0;
        }
        .pulse-dot.amber {
            background: var(--amber);
            box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
        }
        .pulse-dot.cyan {
            background: var(--cyan);
            box-shadow: 0 0 0 0 rgba(6, 182, 212, 0.7);
        }
        @keyframes gwPulse {
            0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
            70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
            100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }

        /* Status Banner Ribbon */
        .status-ribbon {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 13px 18px;
            border-radius: 13px;
            margin-bottom: 18px;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-hairline);
        }
        .status-ribbon.healthy {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.12), rgba(15, 23, 42, 0.72) 55%);
            border-color: rgba(16, 185, 129, 0.30);
        }
        .status-ribbon.warning {
            background: linear-gradient(90deg, rgba(245, 158, 11, 0.14), rgba(15, 23, 42, 0.74) 55%);
            border-color: rgba(245, 158, 11, 0.34);
        }
        .status-ribbon.neutral {
            background: linear-gradient(90deg, rgba(6, 182, 212, 0.11), rgba(15, 23, 42, 0.72) 55%);
            border-color: rgba(6, 182, 212, 0.28);
        }
        .status-left {
            display: flex;
            align-items: center;
            gap: 11px;
            font-size: 0.88rem;
            font-weight: 600;
            color: #F1F5F9;
        }
        .status-chips {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .meta-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            font-family: var(--font-mono);
            font-size: 0.74rem;
            color: #CBD5E1;
            white-space: nowrap;
        }
        .meta-chip strong {
            color: #F8FAFC;
            font-weight: 600;
        }

        /* Bento KPI Cards */
        .kpi-card {
            position: relative;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 152px;
            background: linear-gradient(180deg, rgba(17, 24, 39, 0.84) 0%, rgba(11, 17, 32, 0.78) 100%);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 16px 18px 15px 18px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
            margin-bottom: 8px;
        }
        .kpi-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: var(--accent-line, linear-gradient(90deg, #8B5CF6, #06B6D4));
            opacity: 0.85;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(139, 92, 246, 0.36);
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.38);
        }
        .kpi-card.violet { --accent-line: linear-gradient(90deg, #8B5CF6, #6366F1); }
        .kpi-card.emerald { --accent-line: linear-gradient(90deg, #10B981, #34D399); }
        .kpi-card.cyan { --accent-line: linear-gradient(90deg, #06B6D4, #38BDF8); }
        .kpi-card.indigo { --accent-line: linear-gradient(90deg, #818CF8, #22D3EE); }
        .kpi-card.amber { --accent-line: linear-gradient(90deg, #F59E0B, #FBBF24); }
        .kpi-card.rose { --accent-line: linear-gradient(90deg, #F43F5E, #FB7185); }

        .kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            min-height: 34px;
            margin-bottom: 6px;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-secondary);
        }
        .kpi-icon {
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.14);
            color: #CBD5E1;
        }
        .kpi-card.violet .kpi-icon {
            background: rgba(139, 92, 246, 0.14);
            border-color: rgba(139, 92, 246, 0.28);
            color: #C4B5FD;
        }
        .kpi-card.emerald .kpi-icon {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.28);
            color: #6EE7B7;
        }
        .kpi-card.cyan .kpi-icon {
            background: rgba(6, 182, 212, 0.14);
            border-color: rgba(6, 182, 212, 0.28);
            color: #67E8F9;
        }
        .kpi-card.indigo .kpi-icon {
            background: rgba(99, 102, 241, 0.14);
            border-color: rgba(99, 102, 241, 0.28);
            color: #A5B4FC;
        }
        .kpi-card.amber .kpi-icon {
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(245, 158, 11, 0.28);
            color: #FCD34D;
        }
        .kpi-card.rose .kpi-icon {
            background: rgba(244, 63, 94, 0.14);
            border-color: rgba(244, 63, 94, 0.28);
            color: #FDA4AF;
        }
        .kpi-value {
            font-family: var(--font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.32rem, 1.6vw, 1.72rem);
            font-weight: 700;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            line-height: 1.15;
            white-space: nowrap;
            margin-bottom: 8px;
        }
        .kpi-sub {
            font-size: 0.75rem;
            line-height: 1.35;
            min-height: 32px;
            color: var(--text-secondary);
            font-family: var(--font-mono);
        }

        /* Segmented Pill Navigation Tabs */
        [data-testid="stTabs"],
        .stTabs {
            margin-top: 10px;
        }
        [data-testid="stTabs"] [role="tablist"],
        .stTabs [data-baseweb="tab-list"] {
            gap: 18px !important;
            background: rgba(15, 23, 42, 0.78) !important;
            border: 1px solid rgba(148, 163, 184, 0.15) !important;
            border-radius: 13px !important;
            padding: 4px 16px !important;
            margin-bottom: 18px !important;
            backdrop-filter: blur(12px);
            width: fit-content !important;
        }
        [data-testid="stTabs"] button[role="tab"],
        .stTabs button[data-baseweb="tab"] {
            height: 38px !important;
            padding: 0 18px !important;
            border-radius: 9px !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: var(--text-secondary) !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            transition: all 0.18s ease;
        }
        [data-testid="stTabs"] button[role="tab"] p,
        .stTabs button[data-baseweb="tab"] p {
            margin: 0 !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stTabs"] button[role="tab"]:hover,
        .stTabs button[data-baseweb="tab"]:hover {
            color: #F8FAFC !important;
            background: rgba(30, 41, 59, 0.65) !important;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
        .stTabs button[data-baseweb="tab"][aria-selected="true"] {
            color: #FFFFFF !important;
            background: linear-gradient(
                135deg,
                rgba(139, 92, 246, 0.36),
                rgba(6, 182, 212, 0.24)
            ) !important;
            border: 1px solid rgba(139, 92, 246, 0.52) !important;
            border-bottom: 1px solid rgba(139, 92, 246, 0.52) !important;
            box-shadow: 0 4px 14px rgba(139, 92, 246, 0.22) !important;
        }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"],
        [data-testid="stTabs"] [data-baseweb="tab-border"],
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
            opacity: 0 !important;
            background: transparent !important;
        }

        /* Bordered Containers -> Glassmorphic Panels */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 42, 0.54) !important;
            border: 1px solid rgba(148, 163, 184, 0.13) !important;
            border-radius: 14px !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.22);
        }

        /* Section Sub-Headers */
        .section-intro {
            font-size: 0.86rem;
            color: var(--text-secondary);
            line-height: 1.55;
            margin-bottom: 14px;
            padding: 10px 14px;
            border-left: 2px solid rgba(139, 92, 246, 0.55);
            background: rgba(15, 23, 42, 0.45);
            border-radius: 0 10px 10px 0;
        }
        .panel-eyebrow {
            font-family: var(--font-mono);
            font-size: 0.70rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #94A3B8;
            margin-bottom: 8px;
        }

        /* Telemetry Strip for Ask AI Results */
        .telemetry-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding: 12px 16px;
            border-radius: 12px;
            margin: 14px 0;
            border: 1px solid var(--border-hairline);
            backdrop-filter: blur(14px);
        }
        .telemetry-strip.success {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.13), rgba(15, 23, 42, 0.74) 55%);
            border-color: rgba(16, 185, 129, 0.34);
        }
        .telemetry-strip.info {
            background: linear-gradient(90deg, rgba(6, 182, 212, 0.13), rgba(15, 23, 42, 0.74) 55%);
            border-color: rgba(6, 182, 212, 0.34);
        }
        .telemetry-strip.warning {
            background: linear-gradient(90deg, rgba(245, 158, 11, 0.13), rgba(15, 23, 42, 0.74) 55%);
            border-color: rgba(245, 158, 11, 0.34);
        }
        .telemetry-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 0.85rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        .telemetry-pill-tag {
            display: inline-flex;
            align-items: center;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-family: var(--font-mono);
            font-weight: 600;
            background: rgba(139, 92, 246, 0.20);
            border: 1px solid rgba(139, 92, 246, 0.40);
            color: #DDD6FE;
        }

        /* PII Notice Pill */
        .pii-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 12px;
            border-radius: 10px;
            margin-bottom: 12px;
            background: rgba(6, 182, 212, 0.10);
            border: 1px solid rgba(6, 182, 212, 0.30);
            color: #A5F3FC;
            font-size: 0.80rem;
        }
        .pii-pill code {
            background: rgba(15, 23, 42, 0.8);
            color: #67E8F9;
            padding: 1px 6px;
            border-radius: 5px;
            font-family: var(--font-mono);
            font-size: 0.76rem;
        }

        /* Eval PASS / FAIL Banner */
        .verdict-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 13px 18px;
            border-radius: 12px;
            margin-bottom: 16px;
            border: 1px solid var(--border-hairline);
        }
        .verdict-banner.pass {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.14), rgba(15, 23, 42, 0.76) 50%);
            border-color: rgba(16, 185, 129, 0.36);
        }
        .verdict-banner.fail {
            background: linear-gradient(90deg, rgba(244, 63, 94, 0.15), rgba(15, 23, 42, 0.76) 50%);
            border-color: rgba(244, 63, 94, 0.38);
        }
        .verdict-tag {
            display: inline-flex;
            align-items: center;
            padding: 3px 10px;
            border-radius: 999px;
            font-family: var(--font-mono);
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.06em;
        }
        .verdict-banner.pass .verdict-tag {
            background: rgba(16, 185, 129, 0.22);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .verdict-banner.fail .verdict-tag {
            background: rgba(244, 63, 94, 0.22);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.45);
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #7C3AED 0%, #0891B2 100%) !important;
            border: 1px solid rgba(167, 139, 250, 0.35) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            box-shadow: 0 6px 20px rgba(124, 58, 237, 0.28);
            transition: transform 0.16s ease, filter 0.16s ease, box-shadow 0.16s ease;
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.09);
            transform: translateY(-1px);
            box-shadow: 0 8px 24px rgba(124, 58, 237, 0.42);
        }
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {
            background: rgba(15, 23, 42, 0.78) !important;
            border: 1px solid rgba(148, 163, 184, 0.20) !important;
            color: #E2E8F0 !important;
            font-weight: 500 !important;
            border-radius: 10px !important;
            transition: border-color 0.16s ease, background 0.16s ease, transform 0.16s ease;
        }
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            border-color: rgba(139, 92, 246, 0.50) !important;
            background: rgba(30, 41, 59, 0.85) !important;
            color: #FFFFFF !important;
            transform: translateY(-1px);
        }

        /* Inputs & Selectboxes */
        [data-testid="stTextInput"] input,
        [data-baseweb="select"] > div {
            background: rgba(7, 11, 20, 0.82) !important;
            border: 1px solid rgba(148, 163, 184, 0.20) !important;
            border-radius: 10px !important;
            color: #F8FAFC !important;
            transition: border-color 0.16s ease, box-shadow 0.16s ease;
        }
        [data-testid="stTextInput"] input:focus,
        [data-baseweb="select"] > div:focus-within {
            border-color: rgba(139, 92, 246, 0.65) !important;
            box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.18) !important;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.50) !important;
            border: 1px solid rgba(148, 163, 184, 0.14) !important;
            border-radius: 12px !important;
            overflow: hidden;
        }
        [data-testid="stExpander"] summary {
            font-weight: 600;
            color: #E2E8F0;
        }
        [data-testid="stExpander"] summary:hover {
            color: #FFFFFF;
        }

        /* Code Blocks & DataFrames */
        [data-testid="stCode"] pre {
            background: rgba(7, 11, 20, 0.90) !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 10px !important;
            font-family: var(--font-mono) !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            overflow: hidden;
        }

        /* Conversation Turn Pill */
        .turn-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-family: var(--font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            color: #C4B5FD;
            background: rgba(139, 92, 246, 0.14);
            border: 1px solid rgba(139, 92, 246, 0.28);
            padding: 2px 9px;
            border-radius: 999px;
            margin-bottom: 6px;
        }

        /* Subtle Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #070B14;
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(148, 163, 184, 0.24);
            border-radius: 999px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(139, 92, 246, 0.50);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    *,
    accent: str = "violet",
    icon_svg: str = _ICON_ACTIVITY,
    tooltip: str = "",
) -> None:
    """Render a sleek Obsidian glassmorphic KPI card."""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtext)
    safe_tip = html.escape(tooltip, quote=True)
    sub_html = f'<div class="kpi-sub">{safe_sub}</div>' if safe_sub else ""
    st.markdown(
        f"""
        <div class="kpi-card {accent}" title="{safe_tip}">
            <div class="kpi-top">
                <div class="kpi-label">{safe_label}</div>
                <div class="kpi-icon">{icon_svg}</div>
            </div>
            <div class="kpi-value">{safe_value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly_fig(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 340,
    show_legend: bool = True,
    bar_radius: int = 6,
) -> go.Figure:
    """Apply unified dark observability theme to any Plotly figure."""
    top_margin = 80 if (title and show_legend) else (56 if title else 24)
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, -apple-system, sans-serif", "color": "#94A3B8", "size": 12},
        "height": height,
        "margin": {"l": 16, "r": 16, "t": top_margin, "b": 24},
        "showlegend": show_legend,
        "hoverlabel": {
            "bgcolor": "#0F172A",
            "bordercolor": "rgba(139, 92, 246, 0.45)",
            "font": {
                "color": "#F8FAFC",
                "family": "JetBrains Mono, monospace",
                "size": 12,
            },
        },
        "xaxis": {
            "showgrid": False,
            "zeroline": False,
            "linecolor": "rgba(148, 163, 184, 0.16)",
            "tickfont": {"color": "#94A3B8", "size": 11},
            "title_font": {"color": "#94A3B8", "size": 12},
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": "rgba(148, 163, 184, 0.08)",
            "zeroline": False,
            "linecolor": "rgba(148, 163, 184, 0.12)",
            "tickfont": {"color": "#94A3B8", "size": 11},
            "title_font": {"color": "#94A3B8", "size": 12},
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "font": {"size": 15, "color": "#F8FAFC", "family": "Inter, sans-serif"},
        }
    if show_legend:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#CBD5E1", "size": 11},
            "title_text": "",
        }
    if bar_radius > 0:
        layout_kwargs["barcornerradius"] = bar_radius

    fig.update_layout(**layout_kwargs)
    return fig


def _query_df(conn: psycopg.Connection, sql: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(ttl=15)
def load_tables(
    db_url: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with psycopg.connect(db_url) as conn:
        calls = _query_df(
            conn,
            """SELECT id, model, tokens_in, tokens_out, latency_ms, cost_usd, cache_status,
                      prompt_hash, tenant_id, cache_lookup_ms, upstream_ms, created_at
               FROM calls ORDER BY created_at""",
        )
        judgments = _query_df(
            conn,
            """SELECT id, call_id, fresh_response, cached_response, score, verdict, created_at
               FROM judgments ORDER BY created_at""",
        )
        eval_runs = _query_df(
            conn,
            """SELECT id, run_id, question, gold_sql, pred_sql, correct, cache_mode, steps,
                      cost_usd, latency_ms, created_at
               FROM eval_runs ORDER BY created_at""",
        )
        feedback = _query_df(
            conn,
            """SELECT id, tenant_id, question, sql, answer, rating, comment, cache_status,
                      created_at
               FROM feedback ORDER BY created_at DESC""",
        )
    return calls, judgments, eval_runs, feedback


def _fmt_latency(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.0f} ms"


def _gateway_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if GATEWAY_API_KEY:
        headers["Authorization"] = f"Bearer {GATEWAY_API_KEY}"
    return headers


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                {_BRAND_LOGO}
                <div>
                    <div class="sidebar-brand-title">SQL Analyst Gateway</div>
                    <div class="sidebar-brand-sub">Control Center</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Refresh now", use_container_width=True, type="primary"):
            st.cache_data.clear()
            st.rerun()
        st.markdown(
            """
            <div class="sidebar-sync-pill">
                <span class="pulse-dot"></span>
                <span>Auto-refreshes every 15s</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-section-label">Quick Glossary</div>', unsafe_allow_html=True)
        glossary_html = "".join(
            f"""
            <div class="glossary-card">
                <div class="glossary-head">
                    <span class="glossary-dot" style="background:{color};"></span>
                    <span>{html.escape(term)}</span>
                </div>
                <div class="glossary-desc">{html.escape(desc)}</div>
            </div>
            """
            for color, term, desc in _GLOSSARY_ITEMS
        )
        st.markdown(glossary_html, unsafe_allow_html=True)


def _render_status_banner(
    total_calls: int,
    hits: int,
    hit_rate: float,
    dollars_saved: float,
    eval_acc: float | None,
    avg_score: float | None,
    drift_count: int,
) -> None:
    if total_calls == 0:
        st.markdown(
            """
            <div class="status-ribbon neutral">
                <div class="status-left">
                    <span class="pulse-dot cyan"></span>
                    <span>No gateway calls yet. Ask a question in <strong>Ask AI</strong>
                    or run evals.</span>
                </div>
                <div class="status-chips">
                    <span class="meta-chip">Status <strong>Standby</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    chips = [
        f'<span class="meta-chip">Calls <strong>{total_calls:,}</strong></span>',
        f'<span class="meta-chip">Cached <strong>{hits:,} ({hit_rate:.1f}%)</strong></span>',
        f'<span class="meta-chip">Saved <strong>${dollars_saved:.4f}</strong></span>',
    ]
    if eval_acc is not None:
        chips.append(f'<span class="meta-chip">Eval <strong>{eval_acc:.1f}%</strong></span>')
    if avg_score is not None:
        chips.append(f'<span class="meta-chip">Judge <strong>{avg_score:.2f}/1.00</strong></span>')

    if drift_count > 0:
        variant = "warning"
        dot_cls = "pulse-dot amber"
        headline = f"Quality drift detected ({drift_count} flagged)."
    elif (eval_acc is None or eval_acc >= 90.0) and (avg_score is None or avg_score >= 0.8):
        variant = "healthy"
        dot_cls = "pulse-dot"
        headline = "System healthy — caching is saving cost with no accuracy drop."
    else:
        variant = "neutral"
        dot_cls = "pulse-dot cyan"
        headline = "Gateway telemetry active — review accuracy and judge scores below."

    st.markdown(
        f"""
        <div class="status-ribbon {variant}">
            <div class="status-left">
                <span class="{dot_cls}"></span>
                <span>{html.escape(headline)}</span>
            </div>
            <div class="status-chips">{"".join(chips)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _cache_badge_for_result(res: dict) -> tuple[str, str]:
    if res.get("route") == "direct_db":
        intent = res.get("intent") or "direct"
        return "success", f"Direct DB — 0 LLM Calls ($0) · intent: {intent}"
    if res.get("question_cache_hit"):
        sim = res.get("similarity")
        sim_txt = f" (sim {sim:.3f})" if sim is not None else ""
        return "success", f"Question Semantic Hit ($0 LLM){sim_txt}"
    statuses = [s for s in (res.get("cache_statuses") or []) if s]
    if statuses and all(s == "exact" for s in statuses):
        return "success", "Exact Cache Hit ($0)"
    if any(s in ("exact", "semantic") for s in statuses):
        return "info", f"Partial Cache Hit ({', '.join(statuses)})"
    return "warning", "Live Gemini (Miss)"


def infer_chart_spec(df: pd.DataFrame) -> dict | None:
    """Infer an automatic Plotly chart or KPI card from a SQL result DataFrame."""
    if df is None or df.empty:
        return None
    return _infer_chart_spec_raw(list(df.columns), df.values.tolist())


def _render_result_visuals(data_payload: dict | None) -> None:
    """Render auto-detected KPI/Plotly chart, interactive dataframe, and CSV export."""
    if not data_payload or not data_payload.get("columns"):
        return
    cols = list(data_payload.get("columns") or [])
    rows = list(data_payload.get("rows") or [])
    if not rows:
        return
    df = pd.DataFrame(rows, columns=cols)
    masked_cols = data_payload.get("pii_masked_columns") or []
    if masked_cols:
        code_tags = ", ".join(f"<code>{html.escape(str(c))}</code>" for c in masked_cols)
        st.markdown(
            f'<div class="pii-pill">{_ICON_SHIELD} '
            f"<span>PII masking applied to column(s): {code_tags}</span></div>",
            unsafe_allow_html=True,
        )

    spec = data_payload.get("chart_spec") or infer_chart_spec(df)
    if spec:
        if spec["kind"] == "kpi":
            kpi_col, _ = st.columns([1, 2])
            with kpi_col:
                _render_kpi_card(
                    spec["label"].replace("_", " ").title(),
                    f"{spec['value']:,.2f}",
                    "Query Result KPI",
                    accent="cyan",
                    icon_svg=_ICON_ACTIVITY,
                )
        elif spec["kind"] == "line":
            plot_df = df.copy()
            plot_df[spec["y"]] = pd.to_numeric(plot_df[spec["y"]], errors="coerce")
            fig = px.line(
                plot_df,
                x=spec["x"],
                y=spec["y"],
                markers=True,
                color_discrete_sequence=["#06B6D4"],
            )
            fig.update_traces(line={"width": 2.8}, marker={"size": 7})
            _style_plotly_fig(fig, height=310, show_legend=False, bar_radius=0)
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)
        elif spec["kind"] == "bar":
            plot_df = df.copy()
            plot_df[spec["y"]] = pd.to_numeric(plot_df[spec["y"]], errors="coerce")
            fig = px.bar(
                plot_df,
                x=spec["x"],
                y=spec["y"],
                color_discrete_sequence=["#8B5CF6"],
            )
            _style_plotly_fig(fig, height=310, show_legend=False)
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="sql_analyst_result.csv",
        mime="text/csv",
    )


def _render_ask_tab(feedback_df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="section-intro">
            Ask plain-English analytics questions (including multi-turn follow-ups like
            <em>"Now filter to US only"</em>). Requests route through the secured FastAPI gateway
            with tenant-scoped caching, PII masking, and self-healing feedback.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = f"st-{uuid.uuid4().hex[:10]}"
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []

    with st.container(border=True):
        st.markdown('<div class="panel-eyebrow">Query Composer</div>', unsafe_allow_html=True)
        col_q, col_t, col_r = st.columns([5.0, 1.4, 1.2], vertical_alignment="bottom")
        with col_q:
            question = st.text_input(
                "Question",
                placeholder="e.g., Top 5 customers by revenue on completed orders?",
                label_visibility="collapsed",
            )
        with col_t:
            tenant_id = st.selectbox("Tenant", ["default", "sales", "finance"], index=0)
        with col_r:
            if st.button("New chat", use_container_width=True):
                old_sid = st.session_state["chat_session_id"]
                try:
                    httpx.delete(
                        f"{GATEWAY_URL}/sessions/{old_sid}",
                        headers={**_gateway_headers(), "X-Tenant-Id": tenant_id},
                        timeout=10,
                    )
                except httpx.HTTPError:
                    pass
                st.session_state["chat_session_id"] = f"st-{uuid.uuid4().hex[:10]}"
                st.session_state["chat_turns"] = []
                st.session_state.pop("last_ask", None)
                st.rerun()

        act_col, bypass_col, meta_col = st.columns([1.2, 2.0, 4.4], vertical_alignment="center")
        with act_col:
            ask_clicked = st.button("Ask", type="primary", use_container_width=True)
        with bypass_col:
            bypass = st.toggle("Bypass cache", value=False)
        with meta_col:
            sid_safe = html.escape(str(st.session_state["chat_session_id"]))
            st.markdown(
                f'<div style="text-align:right;font-family:var(--font-mono);'
                f'font-size:0.74rem;color:#64748B;">Session <code>{sid_safe}</code></div>',
                unsafe_allow_html=True,
            )

    if ask_clicked:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            status_slot = st.empty()
            with st.spinner("Running SQL analyst agent..."):
                try:
                    resp = post_gateway_with_retry(
                        f"{GATEWAY_URL}/ask",
                        headers=_gateway_headers(),
                        json_body={
                            "question": question.strip(),
                            "tenant_id": tenant_id,
                            "bypass_cache": bypass,
                            "session_id": st.session_state["chat_session_id"],
                        },
                        timeout=120,
                        on_retry=lambda nxt, tot, why: status_slot.info(
                            f"Gateway is waking up from idle sleep ({why}) — "
                            f"retrying automatically (attempt {nxt}/{tot})..."
                        ),
                    )
                    status_slot.empty()
                    if resp.status_code != 200:
                        st.error(format_gateway_error(resp))
                    else:
                        data = resp.json()
                        data["_question"] = question.strip()
                        st.session_state["last_ask"] = data
                        st.session_state["chat_turns"].append(
                            {
                                "question": question.strip(),
                                "answer": data.get("answer") or "",
                                "route": data.get("route") or "",
                                "used_history": bool(data.get("used_history", False)),
                            }
                        )
                        st.cache_data.clear()
                except httpx.HTTPError as e:
                    status_slot.empty()
                    st.error(f"Could not reach gateway at {GATEWAY_URL}: {e}")

    res = st.session_state.get("last_ask")
    if res:
        level, badge = _cache_badge_for_result(res)
        dot_cls = (
            "pulse-dot"
            if level == "success"
            else ("pulse-dot cyan" if level == "info" else "pulse-dot amber")
        )
        ctx_pill = (
            '<span class="telemetry-pill-tag">Follow-up context</span>'
            if res.get("used_history")
            else ""
        )
        tenant_val = html.escape(str(res.get("tenant_id", "default")))
        steps_val = int(res.get("steps", 0))
        cost_val = f"${float(res.get('cost_usd', 0.0)):.6f}"
        lat_val = _fmt_latency(float(res.get("latency_ms", 0.0)))

        st.markdown(
            f"""
            <div class="telemetry-strip {level}">
                <div class="telemetry-badge">
                    <span class="{dot_cls}"></span>
                    <span>{html.escape(badge)}</span>
                    {ctx_pill}
                </div>
                <div class="status-chips">
                    <span class="meta-chip">Tenant <strong>{tenant_val}</strong></span>
                    <span class="meta-chip">Steps <strong>{steps_val}</strong></span>
                    <span class="meta-chip">Cost <strong>{cost_val}</strong></span>
                    <span class="meta-chip">Latency <strong>{lat_val}</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown('<div class="panel-eyebrow">Analyst Response</div>', unsafe_allow_html=True)
            st.markdown(res.get("answer") or "_No answer returned._")

        _render_result_visuals(res.get("data"))
        sqls = res.get("sqls") or []
        last_sql = sqls[-1] if sqls else ""
        if last_sql:
            st.markdown(
                '<div class="panel-eyebrow" style="margin-top:14px;">Generated SQL</div>',
                unsafe_allow_html=True,
            )
            st.code(last_sql, language="sql")

        with st.container(border=True):
            st.markdown(
                '<div class="panel-eyebrow">Quality Feedback & Cache Flywheel</div>',
                unsafe_allow_html=True,
            )
            comment = st.text_input(
                "Optional feedback note",
                key="fb_note",
                placeholder="Add a brief note about accuracy or formatting (optional)...",
            )
            b_up, b_down, _spacer = st.columns([1.3, 1.5, 3.2])
            cache_status = ",".join(str(s) for s in (res.get("cache_statuses") or []) if s)
            for btn, rating, label in (
                (b_up, "up", "Helpful (Pin SQL)"),
                (b_down, "down", "Needs work (Evict Cache)"),
            ):
                with btn:
                    if st.button(label, key=f"fb_{rating}", use_container_width=True):
                        try:
                            fb_resp = post_gateway_with_retry(
                                f"{GATEWAY_URL}/feedback",
                                headers=_gateway_headers(),
                                json_body={
                                    "tenant_id": res.get("tenant_id", "default"),
                                    "question": res.get("_question", ""),
                                    "sql": last_sql,
                                    "answer": res.get("answer", ""),
                                    "rating": rating,
                                    "comment": comment,
                                    "cache_status": cache_status,
                                    "cache_scope": res.get("cache_scope", ""),
                                },
                                timeout=20,
                                retry_delays=(4.0, 8.0),
                            )
                            if fb_resp.status_code == 200:
                                fb_json = fb_resp.json()
                                action = fb_json.get("cache_action", "none")
                                if action == "evicted":
                                    st.warning(
                                        f"Feedback saved · Evicted "
                                        f"{fb_json.get('evicted_count', 0)} "
                                        "cached entry(s) so future queries refresh live."
                                    )
                                elif action == "pinned":
                                    st.success("Feedback saved · Verified SQL pinned to cache.")
                                else:
                                    st.success("Feedback saved.")
                                st.cache_data.clear()
                            else:
                                st.error(format_gateway_error(fb_resp))
                        except httpx.HTTPError as e:
                            st.error(f"Feedback request failed: {e}")

    if len(st.session_state.get("chat_turns", [])) > 1:
        with st.expander(
            f"Conversation history ({len(st.session_state['chat_turns'])} turns · "
            f"session `{st.session_state['chat_session_id']}`)"
        ):
            for idx, turn in enumerate(st.session_state["chat_turns"], start=1):
                route_safe = html.escape(str(turn["route"]))
                st.markdown(
                    f'<div class="turn-pill">Turn {idx} · {route_safe} · '
                    f"Follow-up: {turn['used_history']}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{turn['question']}**")
                st.markdown(turn["answer"])
                st.divider()

    with st.expander("Saved feedback & gold.json export preview"):
        if feedback_df.empty:
            st.info("No feedback submitted yet.")
        else:
            view = feedback_df.head(30).rename(
                columns={
                    "created_at": "Time",
                    "tenant_id": "Tenant",
                    "rating": "Rating",
                    "question": "Question",
                    "sql": "SQL",
                    "comment": "Note",
                }
            )
            st.dataframe(
                view[["Time", "Tenant", "Rating", "Question", "SQL", "Note"]],
                use_container_width=True,
                hide_index=True,
            )
            up_rows = feedback_df[
                (feedback_df["rating"] == "up") & feedback_df["sql"].notna()
            ].head(10)
            if not up_rows.empty:
                preview = [
                    {
                        "id": f"fb_{int(r['id'])}",
                        "category": "feedback",
                        "question": str(r["question"]),
                        "gold_sql": str(r["sql"]),
                        "is_safety": False,
                    }
                    for _, r in up_rows.iterrows()
                ]
                st.caption("Copy verified thumbs-up entries into `evals/gold.json`:")
                st.code(json.dumps(preview, indent=2), language="json")


def _render_cost_tab(calls_df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="section-intro">
            Each request either calls Gemini live (<strong>Miss</strong>), reuses an identical
            prompt (<strong>Exact Cache</strong>), or matches a paraphrase via pgvector
            (<strong>Semantic Cache</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )
    if calls_df.empty:
        st.info("No gateway calls logged yet.")
        return

    tenants = sorted(calls_df["tenant_id"].dropna().astype(str).unique().tolist())
    filter_col, _spacer = st.columns([1.6, 4.4])
    with filter_col:
        selected_tenant = st.selectbox(
            "Filter by tenant", ["All tenants", *tenants], index=0, key="cost_tenant_filter"
        )
    scoped_df = (
        calls_df
        if selected_tenant == "All tenants"
        else calls_df[calls_df["tenant_id"] == selected_tenant]
    )
    if scoped_df.empty:
        st.info("No calls for this tenant yet.")
        return

    left, right = st.columns(2)
    status_order = ["direct", "exact", "semantic", "miss"]
    ordered_labels = [_STATUS_LABELS[k] for k in status_order]

    with left:
        status_counts = (
            scoped_df["cache_status"]
            .value_counts()
            .reindex(status_order, fill_value=0)
            .reset_index()
        )
        status_counts.columns = ["cache_status", "count"]
        status_counts["Result"] = status_counts["cache_status"].map(_STATUS_LABELS)
        fig_hits = px.bar(
            status_counts,
            x="Result",
            y="count",
            color="Result",
            text_auto=True,
            color_discrete_map=_STATUS_COLORS,
            category_orders={"Result": ordered_labels},
            labels={"count": "Number of Calls", "Result": ""},
        )
        fig_hits.update_traces(
            textfont={"color": "#F8FAFC", "size": 12},
            textposition="outside",
            cliponaxis=False,
        )
        _style_plotly_fig(fig_hits, title="Calls by Cache Result", height=340, show_legend=False)
        with st.container(border=True):
            st.plotly_chart(fig_hits, use_container_width=True, config=_PLOTLY_CONFIG)

    with right:
        lat_rows = []
        for status in status_order:
            grp = scoped_df[scoped_df["cache_status"] == status]
            if grp.empty:
                continue
            label = _STATUS_LABELS[status]
            lat_rows.append(
                {
                    "Result": label,
                    "Metric": "Typical (p50)",
                    "latency_ms": float(grp["latency_ms"].quantile(0.50)),
                }
            )
            lat_rows.append(
                {
                    "Result": label,
                    "Metric": "Slowest 5% (p95)",
                    "latency_ms": float(grp["latency_ms"].quantile(0.95)),
                }
            )
        fig_lat = px.bar(
            pd.DataFrame(lat_rows),
            x="Result",
            y="latency_ms",
            color="Metric",
            barmode="group",
            text_auto=".0f",
            color_discrete_map={"Typical (p50)": "#06B6D4", "Slowest 5% (p95)": "#64748B"},
            category_orders={"Result": ordered_labels},
            labels={"latency_ms": "Latency (ms)", "Result": ""},
        )
        fig_lat.update_traces(
            textfont={"color": "#E2E8F0", "size": 11},
            textposition="outside",
            cliponaxis=False,
        )
        _style_plotly_fig(
            fig_lat, title="Response Time: Typical vs Slowest 5%", height=340, show_legend=True
        )
        with st.container(border=True):
            st.plotly_chart(fig_lat, use_container_width=True, config=_PLOTLY_CONFIG)

    bd_rows = []
    for status in status_order:
        grp = scoped_df[scoped_df["cache_status"] == status]
        if grp.empty:
            continue
        label = _STATUS_LABELS[status]
        avg_total = float(grp["latency_ms"].mean())
        avg_cache = float(grp["cache_lookup_ms"].mean())
        avg_up = float(grp["upstream_ms"].mean())
        avg_overhead = max(0.0, avg_total - avg_cache - avg_up)
        bd_rows.extend(
            [
                {"Result": label, "Phase": "Cache Lookup (ms)", "ms": avg_cache},
                {"Result": label, "Phase": "Upstream LLM (ms)", "ms": avg_up},
                {"Result": label, "Phase": "Overhead (ms)", "ms": avg_overhead},
            ]
        )
    if bd_rows:
        fig_bd = px.bar(
            pd.DataFrame(bd_rows),
            x="Result",
            y="ms",
            color="Phase",
            barmode="stack",
            color_discrete_map={
                "Cache Lookup (ms)": "#06B6D4",
                "Upstream LLM (ms)": "#8B5CF6",
                "Overhead (ms)": "#475569",
            },
            category_orders={"Result": ordered_labels},
            labels={"ms": "Avg Latency (ms)", "Result": ""},
        )
        _style_plotly_fig(
            fig_bd, title="Average Latency Breakdown by Phase", height=320, show_legend=True
        )
        with st.container(border=True):
            st.plotly_chart(fig_bd, use_container_width=True, config=_PLOTLY_CONFIG)

    with st.expander("View recent gateway calls"):
        recent = scoped_df.sort_values("created_at", ascending=False).head(25).copy()
        recent["Status"] = recent["cache_status"].map(_STATUS_LABELS).fillna(recent["cache_status"])
        recent["Latency"] = recent["latency_ms"].apply(lambda v: _fmt_latency(float(v)))
        recent["Cache (ms)"] = recent["cache_lookup_ms"].apply(lambda v: f"{float(v):.0f}")
        recent["Upstream (ms)"] = recent["upstream_ms"].apply(lambda v: f"{float(v):.0f}")
        recent["Cost ($)"] = recent["cost_usd"].apply(lambda v: f"{float(v):.6f}")
        recent = recent.rename(
            columns={"created_at": "Time", "tenant_id": "Tenant", "model": "Model"}
        )
        st.dataframe(
            recent[
                [
                    "Time",
                    "Tenant",
                    "Model",
                    "Status",
                    "Latency",
                    "Cache (ms)",
                    "Upstream (ms)",
                    "Cost ($)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_accuracy_tab(eval_df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="section-intro">
            Verifies that turning caching ON does not reduce SQL accuracy
            (target: drop &le; 2.0 percentage points).
        </div>
        """,
        unsafe_allow_html=True,
    )
    if eval_df.empty:
        st.info("No eval runs recorded yet. Run `python -m evals.run_eval`.")
        return

    run_summary = (
        eval_df.groupby(["run_id", "cache_mode"], as_index=False)
        .agg(
            questions=("id", "count"),
            accuracy_pct=("correct", lambda s: float(s.mean() * 100.0)),
            avg_steps=("steps", "mean"),
            total_cost_usd=("cost_usd", "sum"),
            p50_latency_ms=("latency_ms", lambda s: float(s.quantile(0.50))),
            latest_at=("created_at", "max"),
        )
        .sort_values("latest_at")
    )

    off_runs = run_summary[run_summary["cache_mode"] == "off"]
    on_runs = run_summary[run_summary["cache_mode"] == "on"]
    if not off_runs.empty and not on_runs.empty:
        off_acc = float(off_runs.iloc[-1]["accuracy_pct"])
        on_acc = float(on_runs.iloc[-1]["accuracy_pct"])
        drop = off_acc - on_acc
        passed = drop <= 2.0
        cls = "pass" if passed else "fail"
        tag = "PASS" if passed else "FAIL"
        st.markdown(
            f"""
            <div class="verdict-banner {cls}">
                <div class="status-left">
                    <span class="verdict-tag">{tag}</span>
                    <span>Latest Cache OFF vs Cache ON accuracy gate (target &le; 2.0 pts)</span>
                </div>
                <div class="status-chips">
                    <span class="meta-chip">Cache OFF <strong>{off_acc:.1f}%</strong></span>
                    <span class="meta-chip">Cache ON <strong>{on_acc:.1f}%</strong></span>
                    <span class="meta-chip">Drop <strong>{drop:.1f} pts</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig_eval = px.bar(
        run_summary,
        x="run_id",
        y="accuracy_pct",
        color="cache_mode",
        barmode="group",
        text_auto=".1f",
        color_discrete_map=_CACHE_MODE_COLORS,
        range_y=[0, 112],
        labels={"run_id": "Run ID", "accuracy_pct": "Accuracy (%)", "cache_mode": "Cache"},
    )
    fig_eval.update_traces(
        textfont={"color": "#F8FAFC", "size": 11},
        textposition="outside",
        cliponaxis=False,
    )
    _style_plotly_fig(
        fig_eval,
        title="SQL Accuracy (%) by Eval Run and Cache Mode",
        height=350,
        show_legend=True,
    )
    with st.container(border=True):
        st.plotly_chart(fig_eval, use_container_width=True, config=_PLOTLY_CONFIG)

    table = run_summary.copy()
    table["Median Latency"] = table["p50_latency_ms"].apply(lambda v: _fmt_latency(float(v)))
    table["Avg Steps"] = table["avg_steps"].round(1)
    table["Cost ($)"] = table["total_cost_usd"].apply(lambda v: f"{float(v):.6f}")
    table["Accuracy (%)"] = table["accuracy_pct"].round(1)
    table = table.rename(
        columns={"run_id": "Run ID", "cache_mode": "Cache", "questions": "Questions"}
    )
    cols = ["Run ID", "Cache", "Questions", "Accuracy (%)", "Avg Steps", "Cost ($)"]
    cols.append("Median Latency")
    st.dataframe(table[cols], use_container_width=True, hide_index=True)

    with st.expander("Inspect individual eval questions & SQL"):
        details = eval_df.sort_values("created_at", ascending=False).copy()
        details["Result"] = details["correct"].apply(lambda ok: "PASS" if ok else "FAIL")
        details = details.rename(
            columns={
                "run_id": "Run ID",
                "cache_mode": "Cache",
                "question": "Question",
                "pred_sql": "Agent SQL",
                "gold_sql": "Gold SQL",
            }
        )
        st.dataframe(
            details[["Run ID", "Cache", "Result", "Question", "Agent SQL", "Gold SQL"]],
            use_container_width=True,
            hide_index=True,
        )


def _render_quality_tab(judgments_df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="section-intro">
            On a random sample of cache hits, the gateway re-asks Gemini in the background
            and scores whether the cached answer still agrees with a fresh reply.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if judgments_df.empty:
        st.info("No sampled re-judgments recorded yet.")
        return

    checks_run = len(judgments_df)
    avg_score = float(judgments_df["score"].mean())
    verdict_counts = judgments_df["verdict"].value_counts()
    eq_count = int(verdict_counts.get("equivalent", 0))
    drift_flagged = int(verdict_counts.get("drift", 0))

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_kpi_card(
            "Checks Run",
            f"{checks_run:,}",
            "Sampled cache hits",
            accent="violet",
            icon_svg=_ICON_ACTIVITY,
        )
    with m2:
        _render_kpi_card(
            "Average Score",
            f"{avg_score:.2f} / 1.00",
            "Agreement with fresh LLM",
            accent="cyan",
            icon_svg=_ICON_CHECK,
        )
    with m3:
        _render_kpi_card(
            "Equivalent",
            f"{eq_count:,}",
            "Zero semantic drift",
            accent="emerald",
            icon_svg=_ICON_SHIELD,
        )
    with m4:
        _render_kpi_card(
            "Drift Flagged",
            f"{drift_flagged:,}",
            "Requires review" if drift_flagged > 0 else "No drift detected",
            accent="rose" if drift_flagged > 0 else "indigo",
            icon_svg=_ICON_ALERT,
        )

    fig_drift = px.scatter(
        judgments_df,
        x="created_at",
        y="score",
        color="verdict",
        color_discrete_map=_VERDICT_COLORS,
        range_y=[0, 1.08],
        labels={"created_at": "Time", "score": "Agreement Score (0-1)", "verdict": "Verdict"},
        hover_data=["call_id", "verdict"],
    )
    fig_drift.update_traces(
        marker={"size": 12, "line": {"width": 1.5, "color": "rgba(248, 250, 252, 0.35)"}}
    )
    fig_drift.add_hline(
        y=0.8,
        line_dash="dot",
        line_color="rgba(148, 163, 184, 0.35)",
        annotation_text="Healthy threshold (0.80)",
        annotation_position="bottom right",
        annotation_font={"color": "#94A3B8", "size": 11},
    )
    _style_plotly_fig(
        fig_drift, title="Agreement Score Over Time", height=350, show_legend=True, bar_radius=0
    )
    with st.container(border=True):
        st.plotly_chart(fig_drift, use_container_width=True, config=_PLOTLY_CONFIG)

    with st.expander("Inspect re-judge comparisons"):
        view = (
            judgments_df.sort_values("created_at", ascending=False)
            .head(50)
            .rename(
                columns={
                    "created_at": "Time",
                    "call_id": "Call ID",
                    "score": "Score",
                    "verdict": "Verdict",
                    "cached_response": "Cached",
                    "fresh_response": "Fresh",
                }
            )
        )
        st.dataframe(
            view[["Time", "Call ID", "Score", "Verdict", "Cached", "Fresh"]],
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="SQL Analyst Gateway",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _render_sidebar()

    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title-group">
                <div class="hero-logo-box">{_BRAND_LOGO}</div>
                <div>
                    <h1 class="hero-title">SQL Analyst <span>Gateway</span></h1>
                    <div class="hero-subtitle">
                        Live overview of caching savings, speed, SQL accuracy, and answer quality.
                    </div>
                </div>
            </div>
            <div class="live-badge">
                <span class="pulse-dot"></span>
                <span>LIVE TELEMETRY · 15S SYNC</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        calls_df, judgments_df, eval_df, feedback_df = load_tables(DB_URL)
    except Exception as e:  # noqa: BLE001 - show friendly message when Postgres is offline
        st.warning(f"Could not connect to Postgres at configured ADMIN_DATABASE_URL: {e}")
        st.info("Start Postgres / check `.env`, run the gateway/evals, then click Refresh now.")
        return

    if not calls_df.empty:
        calls_df["would_cost_usd"] = calls_df.apply(
            lambda r: estimate_cost(str(r["model"]), int(r["tokens_in"]), int(r["tokens_out"])),
            axis=1,
        )
        calls_df["dollars_saved"] = calls_df.apply(
            lambda r: r["would_cost_usd"] if r["cache_status"] in ("exact", "semantic") else 0.0,
            axis=1,
        )
        total_calls = len(calls_df)
        hits = int(calls_df["cache_status"].isin(["exact", "semantic", "direct"]).sum())
        direct_calls = int((calls_df["cache_status"] == "direct").sum())
        hit_rate = (hits / total_calls) * 100.0 if total_calls else 0.0
        total_spend = float(calls_df["cost_usd"].sum())
        dollars_saved = float(calls_df["dollars_saved"].sum())
        p50 = float(calls_df["latency_ms"].quantile(0.50))
        p95 = float(calls_df["latency_ms"].quantile(0.95))
    else:
        total_calls = 0
        hits = 0
        direct_calls = 0
        hit_rate = 0.0
        total_spend = 0.0
        dollars_saved = 0.0
        p50 = 0.0
        p95 = 0.0

    eval_acc = float(eval_df["correct"].mean() * 100.0) if not eval_df.empty else None
    avg_score = float(judgments_df["score"].mean()) if not judgments_df.empty else None
    drift_count = (
        int((judgments_df["verdict"] == "drift").sum()) if not judgments_df.empty else 0
    )

    _render_status_banner(
        total_calls=total_calls,
        hits=hits,
        hit_rate=hit_rate,
        dollars_saved=dollars_saved,
        eval_acc=eval_acc,
        avg_score=avg_score,
        drift_count=drift_count,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card(
            "LLM Avoided Rate",
            f"{hit_rate:.1f}%",
            f"{hits} of {total_calls} avoided ({direct_calls} direct DB)",
            accent="violet",
            icon_svg=_ICON_SHIELD,
            tooltip="Share of calls answered via Direct DB router or cache without calling Gemini.",
        )
    with c2:
        _render_kpi_card(
            "Money Saved",
            f"${dollars_saved:.4f}",
            f"${total_spend:.4f} spent",
            accent="emerald",
            icon_svg=_ICON_DOLLAR,
            tooltip="Estimated USD avoided by serving exact and semantic cache hits.",
        )
    with c3:
        _render_kpi_card(
            "Typical Response Speed",
            _fmt_latency(p50),
            f"95% under {_fmt_latency(p95)}",
            accent="cyan",
            icon_svg=_ICON_BOLT,
            tooltip="Median (p50) gateway call duration; p95 covers the slowest 5%.",
        )
    with c4:
        _render_kpi_card(
            "Eval Accuracy",
            f"{eval_acc:.1f}%" if eval_acc is not None else "No runs",
            f"Judge: {avg_score:.2f} / 1.00" if avg_score is not None else "No judge samples",
            accent="indigo",
            icon_svg=_ICON_CHECK,
            tooltip="Share of evaluated SQL questions matching the gold query results.",
        )

    tab_ask, tab_cost, tab_accuracy, tab_quality = st.tabs(
        ["Ask AI", "Cost & Caching", "Accuracy (Cache OFF vs ON)", "Quality & Drift"]
    )
    with tab_ask:
        _render_ask_tab(feedback_df)
    with tab_cost:
        _render_cost_tab(calls_df)
    with tab_accuracy:
        _render_accuracy_tab(eval_df)
    with tab_quality:
        _render_quality_tab(judgments_df)


if __name__ == "__main__":
    main()
