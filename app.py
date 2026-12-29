"""Retail Intelligence Multi-Agent AI System — Executive Streamlit Dashboard."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.agents import DEMO_SCENARIOS, RetailMultiAgentSystem
from src.classifier import (
    CATEGORIES,
    DEFAULT_OUTPUT_PATH,
    classify_review_rule_based,
    classify_review_with_groq,
    classify_reviews_df,
    get_classification_summary,
    get_top_review_phrases,
    save_classified_reviews,
)
from src.data_pipeline import (
    DEFAULT_DATA_DIR,
    clean_and_enrich_data,
    defect_rates_by_product,
    discount_impact,
    filter_orders,
    format_pkr,
    get_kpis,
    issue_breakdown_by_city,
    monthly_trend,
    revenue_by_category,
    revenue_by_channel,
    revenue_by_city,
    revenue_by_product,
)
from src.rag_engine import DEFAULT_KB_DIR, RetailRAGEngine

# ---------------------------------------------------------------------------
# Environment & Page Configuration
# ---------------------------------------------------------------------------
load_dotenv(override=False)

st.set_page_config(
    page_title="Retail Intelligence AI",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design Tokens (Black · Charcoal / Slate Grey · Crisp White + Single Accent)
# ---------------------------------------------------------------------------
BG_APP = "#0B0D11"
BG_SURFACE = "#111318"
BG_ELEVATED = "#161922"
BORDER_SUBTLE = "#262B36"
BORDER_STRONG = "#363D4D"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"
ACCENT = "#60A5FA"          # Single restrained steel-blue highlight accent
ACCENT_SOFT = "rgba(96, 165, 250, 0.12)"

# Cohesive monochrome + single-accent Plotly palette
MONO_PALETTE = [
    "#E2E8F0",  # Crisp silver-white
    "#94A3B8",  # Slate 400
    "#64748B",  # Slate 500
    "#475569",  # Slate 600
    "#334155",  # Slate 700
    "#1E293B",  # Slate 800
]

CATEGORY_COLORS = {
    "Positive Feedback": "#E2E8F0",
    "Delivery Issue": "#94A3B8",
    "Product Defect": ACCENT,
    "Billing Issue": "#475569",
    "Fulfillment Issue": "#334155",
}

STATUS_COLORS = {
    "Completed": "#CBD5E1",
    "Returned": "#64748B",
    "Cancelled": "#334155",
}

GROQ_MODEL_OPTIONS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
]

# ---------------------------------------------------------------------------
# Executive CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }}
    .stApp {{
        background-color: {BG_APP};
        color: {TEXT_PRIMARY};
    }}
    header[data-testid="stHeader"] {{
        position: sticky !important;
        top: 0 !important;
        height: 2.75rem !important;
        min-height: 2.75rem !important;
        background: #0E1117 !important;
        border-bottom: 1px solid #1F2430 !important;
        backdrop-filter: none !important;
        box-shadow: none !important;
    }}
    header[data-testid="stHeader"] > div {{
        height: 2.75rem !important;
        min-height: 2.75rem !important;
        align-items: center !important;
    }}
    div[data-testid="stAppDeployButton"],
    #MainMenu,
    footer {{
        display: none !important;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_SURFACE};
        border-right: 1px solid {BORDER_SUBTLE};
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.25rem !important;
    }}
    .block-container {{
        padding-top: 1.25rem !important;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }}

    /* Compact 1-Line Breadcrumb / Context Strip */
    .context-strip {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0 0.1rem 0.7rem 0.1rem;
        margin: 0;
        font-size: 0.76rem;
        color: {TEXT_MUTED};
        letter-spacing: 0.02em;
    }}
    .context-strip-left {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .context-strip-left b {{
        color: #CBD5E1;
        font-weight: 600;
    }}
    .context-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        color: #CBD5E1;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        white-space: nowrap;
    }}
    .context-dot {{
        width: 6px;
        height: 6px;
        border-radius: 999px;
        background: {ACCENT};
    }}

    /* Hero Header Card (supports real interactive toggle inside) */
    .st-key-hero_card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE} !important;
        border-radius: 14px !important;
        padding: 1.25rem 1.6rem 1.2rem 1.6rem !important;
        margin-top: 0 !important;
        margin-bottom: 1.1rem;
    }}
    .hero-eyebrow {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: {ACCENT};
        margin-bottom: 0.35rem;
    }}
    .hero-title {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }}
    .hero-subtitle {{
        font-size: 0.92rem;
        color: {TEXT_SECONDARY};
        margin: 0.42rem 0 0 0;
        line-height: 1.45;
    }}
    .hero-toggle-wrap {{
        display: flex;
        justify-content: flex-end;
        align-items: flex-start;
        padding-top: 0.25rem;
    }}
    .st-key-presenter_toggle_wrap [data-testid="stToggle"] {{
        display: flex;
        justify-content: flex-end;
    }}
    .pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.95rem;
    }}
    .meta-pill {{
        background: {BG_ELEVATED};
        border: 1px solid {BORDER_SUBTLE};
        color: #CBD5E1;
        padding: 0.24rem 0.65rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        font-variant-numeric: tabular-nums;
    }}

    /* Privacy-safe status badge in sidebar */
    .sidebar-brand {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem;
    }}
    .sidebar-sub {{
        font-size: 0.76rem;
        color: {TEXT_MUTED};
        margin-bottom: 0.85rem;
    }}
    .status-badge {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        background: {BG_ELEVATED};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
        padding: 0.48rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: #E2E8F0;
        margin-bottom: 0.65rem;
    }}
    .status-dot {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: {ACCENT};
        flex-shrink: 0;
    }}
    .status-dot-muted {{
        background: {TEXT_MUTED};
    }}
    .sidebar-pill {{
        background: {BG_APP};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 6px;
        padding: 0.34rem 0.58rem;
        font-size: 0.74rem;
        color: {TEXT_SECONDARY};
        margin-bottom: 0.32rem;
        font-variant-numeric: tabular-nums;
    }}
    .sidebar-pill b {{
        color: {TEXT_PRIMARY};
        font-weight: 600;
    }}
    .demo-hint {{
        background: {BG_ELEVATED};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 2px solid {ACCENT};
        border-radius: 8px;
        padding: 0.6rem 0.75rem;
        font-size: 0.76rem;
        line-height: 1.45;
        color: {TEXT_SECONDARY};
    }}
    .demo-hint b {{
        color: {TEXT_PRIMARY};
    }}

    /* Equal-Height Executive KPI Cards */
    .kpi-grid-cell {{
        height: 100%;
    }}
    .kpi-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-top: 2px solid {BORDER_STRONG};
        border-radius: 12px;
        padding: 1rem 1.05rem;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.15s ease;
    }}
    .kpi-card.kpi-highlight {{
        border-top: 2px solid {ACCENT};
    }}
    .kpi-card:hover {{
        border-color: {BORDER_STRONG};
    }}
    .kpi-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {TEXT_MUTED};
        margin-bottom: 0.38rem;
    }}
    .kpi-value {{
        font-size: 1.42rem;
        font-weight: 700;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.025em;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
        font-size: 0.74rem;
        color: {TEXT_SECONDARY};
        margin-top: 0.42rem;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    /* Clean Tabs with Single Accent Underline */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
        gap: 0.35rem;
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding-bottom: 0;
        margin-bottom: 1.1rem;
    }}
    div[data-testid="stTabs"] button[role="tab"] {{
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        color: {TEXT_SECONDARY};
        font-size: 0.88rem;
        font-weight: 500;
        padding: 0.62rem 0.95rem;
        transition: color 0.15s ease, border-color 0.15s ease;
    }}
    div[data-testid="stTabs"] button[role="tab"]:hover {{
        color: {TEXT_PRIMARY};
    }}
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
        color: {TEXT_PRIMARY};
        font-weight: 600;
        border-bottom: 2px solid {ACCENT};
        background: transparent;
    }}
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: {ACCENT} !important;
        height: 2px !important;
    }}
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
        background-color: {BORDER_SUBTLE} !important;
    }}

    /* Section Headings */
    .section-title {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {TEXT_PRIMARY};
        letter-spacing: -0.01em;
        margin: 0.15rem 0 0.2rem 0;
    }}
    .section-sub {{
        font-size: 0.82rem;
        color: {TEXT_SECONDARY};
        margin: 0 0 0.85rem 0;
    }}

    /* Citation, Trace, Agent Roster, and Recommendation Cards */
    .surface-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }}
    .roster-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
        padding: 0.72rem 0.8rem;
        text-align: center;
        height: 100%;
    }}
    .roster-name {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {TEXT_PRIMARY};
    }}
    .roster-role {{
        font-size: 0.72rem;
        color: {TEXT_MUTED};
        margin-top: 0.16rem;
    }}
    .cite-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 3px solid {ACCENT};
        border-radius: 10px;
        padding: 0.88rem 1.05rem;
        margin-bottom: 0.65rem;
    }}
    .cite-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        font-weight: 600;
        color: {TEXT_PRIMARY};
        margin-bottom: 0.4rem;
    }}
    .score-badge {{
        background: {ACCENT_SOFT};
        color: {ACCENT};
        border: 1px solid rgba(96, 165, 250, 0.28);
        padding: 0.14rem 0.52rem;
        border-radius: 6px;
        font-size: 0.71rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }}
    .trace-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 2px solid {BORDER_STRONG};
        border-radius: 9px;
        padding: 0.68rem 0.9rem;
        margin-bottom: 0.45rem;
    }}
    .rec-card {{
        background: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
        padding: 0.88rem 1rem;
        margin-bottom: 0.55rem;
    }}
    .priority-badge {{
        display: inline-block;
        padding: 0.12rem 0.46rem;
        border-radius: 5px;
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-right: 0.5rem;
        font-variant-numeric: tabular-nums;
    }}
    .p0 {{
        background: {ACCENT};
        color: #0B0D11;
    }}
    .p1 {{
        background: #334155;
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_STRONG};
    }}
    .p2 {{
        background: {BG_ELEVATED};
        color: {TEXT_SECONDARY};
        border: 1px solid {BORDER_SUBTLE};
    }}

    /* Clean Buttons & Inputs */
    .stButton > button, .stDownloadButton > button {{
        background-color: {BG_ELEVATED};
        color: #F3F4F6;
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: #3A4150;
        background-color: #262B36;
        color: #FFFFFF;
    }}
    .stButton > button[kind="primary"] {{
        background-color: #F3F4F6;
        color: {BG_APP};
        border-color: #F3F4F6;
        font-weight: 600;
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: #E2E8F0;
        border-color: #E2E8F0;
        color: {BG_APP};
    }}

    /* BaseWeb Dark Theme Overrides: Multiselect Chips, Dropdowns, Inputs & Date Pickers */
    section[data-testid="stSidebar"] span[data-baseweb="tag"],
    span[data-baseweb="tag"] {{
        background-color: #262B36 !important;
        color: #F3F4F6 !important;
        border: 1px solid #3A4150 !important;
        border-radius: 6px !important;
    }}
    section[data-testid="stSidebar"] span[data-baseweb="tag"] > span,
    span[data-baseweb="tag"] > span,
    span[data-baseweb="tag"] span[title] {{
        color: #F3F4F6 !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }}
    section[data-testid="stSidebar"] span[data-baseweb="tag"] svg,
    span[data-baseweb="tag"] svg,
    span[data-baseweb="tag"] [role="presentation"] svg {{
        color: #CBD5E1 !important;
        fill: #CBD5E1 !important;
    }}
    section[data-testid="stSidebar"] span[data-baseweb="tag"] [role="presentation"]:hover svg,
    span[data-baseweb="tag"] [role="presentation"]:hover svg {{
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }}

    /* Select / Multiselect Control Containers */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div {{
        background-color: {BG_ELEVATED} !important;
        border: 1px solid {BORDER_SUBTLE} !important;
        border-radius: 8px !important;
        color: #F3F4F6 !important;
    }}
    div[data-baseweb="select"] > div:focus-within {{
        border-color: #3A4150 !important;
        box-shadow: 0 0 0 1px #3A4150 !important;
    }}
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] svg {{
        color: #F3F4F6 !important;
        fill: #94A3B8 !important;
    }}

    /* Dropdown Popovers, Menus & Options */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"],
    div[role="listbox"] {{
        background-color: {BG_ELEVATED} !important;
        border: 1px solid #3A4150 !important;
        color: #F3F4F6 !important;
        border-radius: 8px !important;
    }}
    li[role="option"],
    div[role="option"] {{
        background-color: transparent !important;
        color: #F3F4F6 !important;
    }}
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"],
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {{
        background-color: #262B36 !important;
        color: #FFFFFF !important;
    }}

    /* Text Inputs, Text Areas & Date Pickers */
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-testid="stDateInput"] > div > div,
    div[data-testid="stTextInput"] > div > div {{
        background-color: {BG_ELEVATED} !important;
        border-color: {BORDER_SUBTLE} !important;
        color: #F3F4F6 !important;
        border-radius: 8px !important;
    }}
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input,
    div[data-testid="stDateInput"] input,
    div[data-testid="stTextInput"] input,
    textarea {{
        background-color: transparent !important;
        color: #F3F4F6 !important;
        -webkit-text-fill-color: #F3F4F6 !important;
    }}
    input::placeholder,
    textarea::placeholder {{
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
    }}

    /* Date Picker Calendar Popover */
    div[data-baseweb="calendar"],
    div[data-baseweb="datepicker"] {{
        background-color: {BG_SURFACE} !important;
        color: #F3F4F6 !important;
    }}
    div[data-baseweb="calendar"] button,
    div[data-baseweb="calendar"] [role="gridcell"] {{
        color: #F3F4F6 !important;
    }}
    div[data-baseweb="calendar"] svg {{
        fill: #CBD5E1 !important;
        color: #CBD5E1 !important;
    }}
    div[data-baseweb="calendar"] [aria-selected="true"] {{
        background-color: #262B36 !important;
        color: #FFFFFF !important;
        border: 1px solid #60A5FA !important;
    }}

    /* Radio, Checkbox & Widget Labels */
    div[data-testid="stWidgetLabel"] label,
    div[data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] label p {{
        color: #CBD5E1 !important;
    }}
    div[data-testid="stChatInput"] > div {{
        background-color: {BG_SURFACE} !important;
        border-color: #3A4150 !important;
    }}
    div[data-testid="stChatInput"] textarea {{
        color: #F3F4F6 !important;
    }}
    div[data-testid="stExpander"] {{
        background-color: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
    }}
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary span,
    div[data-testid="stExpander"] summary p {{
        color: #E2E8F0 !important;
    }}
    div[data-testid="stMetric"] {{
        background-color: {BG_SURFACE};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }}
    hr {{
        border-color: {BORDER_SUBTLE};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers: Secrets Lookup (Privacy-Safe)
# ---------------------------------------------------------------------------
def _get_configured_secret(name: str) -> str:
    """Safely inspect st.secrets and environment variables without exposing values."""
    try:
        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(name, "").strip()


# ---------------------------------------------------------------------------
# Cached Data & RAG Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and cleaning dataset...")
def load_dataset_and_reviews():
    bundle = clean_and_enrich_data(DEFAULT_DATA_DIR)
    classified = classify_reviews_df(bundle.reviews, bundle.orders)
    if not DEFAULT_OUTPUT_PATH.exists():
        save_classified_reviews(classified, DEFAULT_OUTPUT_PATH)
    return bundle, classified


@st.cache_resource(show_spinner="Initializing Policy Knowledge Base...")
def load_rag_engine() -> RetailRAGEngine:
    engine = RetailRAGEngine(kb_dir=DEFAULT_KB_DIR)
    engine.initialize(force_rebuild=False)
    return engine


# ---------------------------------------------------------------------------
# UI Render Helpers
# ---------------------------------------------------------------------------
def render_kpi_card(label: str, value: str, sub: str, highlight: bool = False) -> None:
    cls = "kpi-card kpi-highlight" if highlight else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub" title="{sub}">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=44, b=16),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=11.5, color=TEXT_SECONDARY),
        title=dict(font=dict(size=13.5, color=TEXT_PRIMARY, family="Inter, Segoe UI, sans-serif"), x=0.01),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=TEXT_SECONDARY),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=BG_ELEVATED,
            bordercolor=BORDER_STRONG,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_MUTED, size=11),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor=BORDER_SUBTLE,
        tickfont=dict(color=TEXT_SECONDARY, size=11),
        title_font=dict(color=TEXT_MUTED, size=11),
    )
    return fig


def render_agent_chart(spec: dict[str, Any]) -> None:
    df = pd.DataFrame(spec.get("data", []))
    if df.empty:
        return
    ctype = spec.get("type", "bar")
    title = spec.get("title", "Analysis Chart")
    x = spec.get("x")
    y = spec.get("y")
    y_label = spec.get("y_label", y)

    if ctype == "line":
        fig = px.line(df, x=x, y=y, markers=True, title=title, labels={y: y_label})
        fig.update_traces(line=dict(color=ACCENT, width=2.4), marker=dict(size=6, color=TEXT_PRIMARY))
    else:
        fig = px.bar(
            df,
            x=x,
            y=y,
            title=title,
            labels={y: y_label},
            color_discrete_sequence=[ACCENT],
        )
        fig.update_traces(marker_line_width=0)
    st.plotly_chart(style_plotly_fig(fig, height=300), width="stretch")


# ---------------------------------------------------------------------------
# Load Core Resources
# ---------------------------------------------------------------------------
bundle, classified_df = load_dataset_and_reviews()
rag_engine = load_rag_engine()
rag_stats = rag_engine.get_index_stats()

all_cities = sorted(bundle.orders["city"].unique().tolist())
all_cats = sorted(bundle.orders["category"].unique().tolist())
all_channels = sorted(bundle.orders["channel"].unique().tolist())
all_statuses = sorted(bundle.orders["status"].unique().tolist())
min_d = bundle.orders["order_date"].min().date()
max_d = bundle.orders["order_date"].max().date()

# Initialize filter state cleanly for one-click reset
if "filter_date" not in st.session_state:
    st.session_state["filter_date"] = (min_d, max_d)
if "filter_cities" not in st.session_state:
    st.session_state["filter_cities"] = list(all_cities)
if "filter_cats" not in st.session_state:
    st.session_state["filter_cats"] = list(all_cats)
if "filter_channels" not in st.session_state:
    st.session_state["filter_channels"] = list(all_channels)
if "filter_statuses" not in st.session_state:
    st.session_state["filter_statuses"] = list(all_statuses)
def _reset_filters() -> None:
    st.session_state["filter_date"] = (min_d, max_d)
    st.session_state["filter_cities"] = list(all_cities)
    st.session_state["filter_cats"] = list(all_cats)
    st.session_state["filter_channels"] = list(all_channels)
    st.session_state["filter_statuses"] = list(all_statuses)


# ---------------------------------------------------------------------------
# Backend Credentials (Strict Server-Side Only — Never Shown in UI)
# ---------------------------------------------------------------------------
groq_api_key = _get_configured_secret("GROQ_API_KEY")
_gemini_api_key = _get_configured_secret("GEMINI_API_KEY")  # noqa: F841
_env_model = _get_configured_secret("GROQ_MODEL")
selected_model = _env_model if _env_model in GROQ_MODEL_OPTIONS else GROQ_MODEL_OPTIONS[0]


# ---------------------------------------------------------------------------
# Compact 1-Line Context Strip (Replaces Dead Top Space)
# ---------------------------------------------------------------------------
_is_presenter = bool(st.session_state.get("presenter_mode", False))
_status_label = "Presenter View" if _is_presenter else "Live Workspace"
st.markdown(
    f"""
    <div class="context-strip">
        <div class="context-strip-left">
            <b>Retail Intelligence</b> &nbsp;·&nbsp; 6-Month PK Dataset &nbsp;·&nbsp; Multi-Agent &amp; RAG
        </div>
        <span class="context-pill"><span class="context-dot"></span>{_status_label}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Refined Dark-Slate Hero Card (Presenter Mode Toggle Aligned Inside)
# ---------------------------------------------------------------------------
with st.container(border=True, key="hero_card"):
    h_left, h_right = st.columns([4.4, 1.25], vertical_alignment="top")
    with h_left:
        st.markdown(
            """
            <div class="hero-eyebrow">Enterprise Retail Intelligence</div>
            <h1 class="hero-title">Multi-Agent Retail Analytics & Policy Assistant</h1>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        with st.container(key="presenter_toggle_wrap"):
            presenter_mode = st.toggle(
                "Presenter Mode",
                value=False,
                key="presenter_mode",
                help="Hide technical audit panels and execution traces for clean live demos and screenshots.",
            )

    st.markdown(
        f"""
        <p class="hero-subtitle">
            Unified revenue diagnostics, automated 5-category review triage, cited ChromaDB policy retrieval, and coordinated 5-agent decision support.
        </p>
        <div class="pill-row">
            <span class="meta-pill">{bundle.cleaning_report.clean_orders_rows:,} Clean Orders</span>
            <span class="meta-pill">{len(classified_df):,} Classified Reviews</span>
            <span class="meta-pill">{rag_stats['num_documents']} Policy Docs · {rag_stats['num_chunks']} Chunks</span>
            <span class="meta-pill">{bundle.cleaning_report.date_range[0]} – {bundle.cleaning_report.date_range[1]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Clean Sidebar (Filters & Live Demo Hint Only — Zero Key / Model UI)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Retail Intelligence AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Multi-Agent Analytics & Policy RAG</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("##### Global Filters")

    date_sel = st.date_input(
        "Date Range",
        min_value=min_d,
        max_value=max_d,
        key="filter_date",
    )
    city_sel = st.multiselect(
        "Cities",
        options=all_cities,
        key="filter_cities",
    )

    with st.expander("More Filters", expanded=False):
        cat_sel = st.multiselect(
            "Categories",
            options=all_cats,
            key="filter_cats",
        )
        channel_sel = st.multiselect(
            "Channels",
            options=all_channels,
            key="filter_channels",
        )
        status_sel = st.multiselect(
            "Order Status",
            options=all_statuses,
            key="filter_statuses",
        )

    st.button("Reset Filters", on_click=_reset_filters, width="stretch")

    st.divider()

    st.markdown(
        """
        <div class="demo-hint">
            <b>Live Demo Tip</b><br>
            Open <b>Multi-Agent AI Assistant</b> and click any scenario button to run coordinated analytics, classification, and policy RAG in one step.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Apply global filters safely
if isinstance(date_sel, (tuple, list)) and len(date_sel) == 2:
    date_range_tuple = (pd.Timestamp(date_sel[0]), pd.Timestamp(date_sel[1]))
else:
    date_range_tuple = None

filtered_orders = filter_orders(
    bundle.orders,
    cities=city_sel or all_cities,
    categories=cat_sel or all_cats,
    channels=channel_sel or all_channels,
    statuses=status_sel or all_statuses,
    date_range=date_range_tuple,
)
filtered_reviews = classified_df[classified_df["order_id"].isin(filtered_orders["order_id"])].copy()
kpis = get_kpis(filtered_orders, classified_df)

# ---------------------------------------------------------------------------
# Clean Uniform Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_classifier, tab_rag, tab_agents = st.tabs(
    [
        "Executive Overview",
        "Revenue & Ops EDA",
        "Review Classifier",
        "Policy RAG",
        "Multi-Agent AI Assistant",
    ]
)

# ===========================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ===========================================================================
with tab_overview:
    if filtered_orders.empty:
        st.warning("No orders match the current filters. Reset or widen filters in the sidebar.")
    else:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            render_kpi_card(
                "Net Revenue",
                format_pkr(kpis["net_revenue_pkr"], compact=True),
                f"Gross {format_pkr(kpis['gross_revenue_pkr'], compact=True)}",
                highlight=True,
            )
        with c2:
            render_kpi_card(
                "Realized Revenue",
                format_pkr(kpis["realized_revenue_pkr"], compact=True),
                "Completed orders only",
            )
        with c3:
            render_kpi_card(
                "Clean Orders",
                f"{kpis['total_orders']:,}",
                f"AOV {format_pkr(kpis['avg_order_value_pkr'], compact=True)} · {kpis['total_units']:,} units",
            )
        with c4:
            render_kpi_card(
                "Avg Discount",
                f"{kpis['avg_discount_pct']:.1f}%",
                f"Off {format_pkr(kpis['discount_amount_pkr'], compact=True)}",
            )
        with c5:
            render_kpi_card(
                "Return Rate",
                f"{kpis['return_rate_pct']:.2f}%",
                f"{kpis['returned_orders']:,} ret · {kpis['cancelled_orders']:,} cancel",
            )
        with c6:
            render_kpi_card(
                "Defect Rate",
                f"{kpis['defect_rate_pct']:.1f}%",
                f"Positive {kpis['positive_rate_pct']:.1f}% ({kpis['total_reviews']:,} rev)",
            )

        st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

        # Row 1: Monthly Trend + City Share
        col_l, col_r = st.columns([1.45, 1])
        with col_l:
            mt = monthly_trend(filtered_orders)
            rev_mode = st.radio(
                "Trend Metric",
                ["Net vs Gross Revenue", "Net vs Realized Revenue", "Order Volume"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if rev_mode == "Net vs Gross Revenue":
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Bar(
                        x=mt["order_month_label"],
                        y=mt["gross_revenue_pkr"],
                        name="Gross Revenue",
                        marker_color="#2A3140",
                    )
                )
                fig_t.add_trace(
                    go.Scatter(
                        x=mt["order_month_label"],
                        y=mt["net_revenue_pkr"],
                        name="Net Revenue",
                        mode="lines+markers+text",
                        text=mt["net_revenue_pkr"].map(lambda v: f"{v / 1e6:.1f}M"),
                        textposition="top center",
                        textfont=dict(size=10, color=TEXT_PRIMARY),
                        line=dict(color=ACCENT, width=2.4),
                        marker=dict(size=6, color=TEXT_PRIMARY),
                    )
                )
                fig_t.update_layout(title="Monthly Gross vs Net Revenue (PKR)", yaxis_title="PKR")
            elif rev_mode == "Net vs Realized Revenue":
                fig_t = go.Figure()
                fig_t.add_trace(
                    go.Scatter(
                        x=mt["order_month_label"],
                        y=mt["net_revenue_pkr"],
                        name="Net Revenue",
                        mode="lines+markers",
                        line=dict(color=TEXT_PRIMARY, width=2.2),
                        marker=dict(size=6),
                    )
                )
                fig_t.add_trace(
                    go.Scatter(
                        x=mt["order_month_label"],
                        y=mt["realized_revenue_pkr"],
                        name="Realized (Completed)",
                        mode="lines+markers",
                        line=dict(color=ACCENT, width=2.2, dash="dot"),
                        marker=dict(size=6),
                    )
                )
                fig_t.update_layout(title="Monthly Net vs Realized Revenue (PKR)", yaxis_title="PKR")
            else:
                fig_t = px.bar(
                    mt,
                    x="order_month_label",
                    y="orders",
                    text="orders",
                    title="Monthly Order Volume",
                    color_discrete_sequence=["#94A3B8"],
                )
                fig_t.update_traces(textposition="outside", textfont=dict(size=10, color=TEXT_PRIMARY))
            st.plotly_chart(style_plotly_fig(fig_t, 355), width="stretch")

        with col_r:
            city_df = revenue_by_city(filtered_orders).sort_values("net_revenue_pkr", ascending=True)
            top_city = city_df["city"].iloc[-1] if not city_df.empty else ""
            city_colors = [ACCENT if c == top_city else "#475569" for c in city_df["city"]]
            fig_city = go.Figure(
                go.Bar(
                    x=city_df["net_revenue_pkr"],
                    y=city_df["city"],
                    orientation="h",
                    marker_color=city_colors,
                    text=city_df.apply(
                        lambda r: f"PKR {r['net_revenue_pkr'] / 1e6:.1f}M ({r['revenue_share_pct']:.1f}%)",
                        axis=1,
                    ),
                    textposition="inside",
                    insidetextfont=dict(color=TEXT_PRIMARY, size=10.5),
                )
            )
            fig_city.update_layout(
                title="Net Revenue by City (After Discount)",
                xaxis_title="Net Revenue (PKR)",
                showlegend=False,
            )
            st.plotly_chart(style_plotly_fig(fig_city, 385), width="stretch")

        # Row 2: Category + Channel + Top Defect Rates
        col_a, col_b, col_c = st.columns([1.15, 0.9, 1.15])
        with col_a:
            cat_df = revenue_by_category(filtered_orders)
            fig_cat = px.pie(
                cat_df,
                names="category",
                values="net_revenue_pkr",
                hole=0.58,
                title="Revenue Share by Category",
                color_discrete_sequence=[ACCENT, "#CBD5E1", "#64748B", "#334155"],
            )
            fig_cat.update_traces(
                textinfo="label+percent",
                textfont=dict(color=TEXT_PRIMARY, size=11),
                marker=dict(line=dict(color=BG_APP, width=2)),
            )
            fig_cat.update_layout(showlegend=False)
            st.plotly_chart(style_plotly_fig(fig_cat, 320), width="stretch")

        with col_b:
            chan_df = revenue_by_channel(filtered_orders)
            fig_chan = go.Figure(
                go.Bar(
                    x=chan_df["channel"],
                    y=chan_df["net_revenue_pkr"],
                    marker_color=["#E2E8F0", "#475569"][: len(chan_df)],
                    text=chan_df.apply(
                        lambda r: f"{r['revenue_share_pct']:.1f}%", axis=1
                    ),
                    textposition="outside",
                    textfont=dict(color=TEXT_PRIMARY, size=11),
                )
            )
            fig_chan.update_layout(
                title="Online vs Store Revenue",
                yaxis_title="Net Revenue (PKR)",
                showlegend=False,
            )
            st.plotly_chart(style_plotly_fig(fig_chan, 320), width="stretch")

        with col_c:
            pd_df = defect_rates_by_product(filtered_orders, classified_df)
            if not pd_df.empty:
                top_pd = pd_df.head(6).sort_values("defect_rate_of_reviews_pct", ascending=True)
                worst_prod = top_pd["product_name"].iloc[-1]
                bar_cols = [ACCENT if p == worst_prod else "#475569" for p in top_pd["product_name"]]
                fig_def = go.Figure(
                    go.Bar(
                        x=top_pd["defect_rate_of_reviews_pct"],
                        y=top_pd["product_name"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=top_pd["defect_rate_of_reviews_pct"].map(lambda v: f"{v:.1f}%"),
                        textposition="outside",
                        textfont=dict(color=TEXT_PRIMARY, size=10.5),
                    )
                )
                fig_def.update_layout(
                    title="Top Defect Rates (% of Reviews)",
                    xaxis_title="Defect Rate (%)",
                    showlegend=False,
                )
                st.plotly_chart(style_plotly_fig(fig_def, 320), width="stretch")

        if not presenter_mode:
            with st.expander("Data Hygiene & Pipeline Audit Report"):
                rep = bundle.cleaning_report
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Raw to Clean Orders", f"{rep.clean_orders_rows:,}", f"-{rep.raw_orders_rows - rep.clean_orders_rows} removed")
                m2.metric("Duplicates Removed", f"{rep.duplicate_order_rows_removed}")
                m3.metric("Orphans Removed", f"{rep.orphan_reviews_removed + rep.orphan_product_ids_removed}")
                m4.metric("Nulls Before Clean", f"{sum(rep.missing_values_before.values())}")
                for note in rep.notes:
                    st.markdown(f"- {note}")

# ===========================================================================
# TAB 2: REVENUE & OPS EDA
# ===========================================================================
with tab_eda:
    if filtered_orders.empty:
        st.warning("No orders match the current filters.")
    else:
        st.markdown('<div class="section-title">Product Profitability, Discounts & Return Diagnostics</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Granular net revenue after discount, volume-return trade-offs, and regional category mix.</div>', unsafe_allow_html=True)

        prod_df = revenue_by_product(filtered_orders)

        col1, col2 = st.columns(2)
        with col1:
            ps = prod_df.sort_values("net_revenue_pkr", ascending=True)
            top_p = ps["product_name"].iloc[-1] if not ps.empty else ""
            fig_prod = go.Figure(
                go.Bar(
                    x=ps["net_revenue_pkr"],
                    y=ps["product_name"],
                    orientation="h",
                    marker_color=[ACCENT if p == top_p else "#475569" for p in ps["product_name"]],
                    text=ps["net_revenue_pkr"].map(lambda v: f"{v / 1e6:.2f}M"),
                    textposition="outside",
                    textfont=dict(color=TEXT_SECONDARY, size=10),
                    hovertemplate="<b>%{y}</b><br>Net Rev: PKR %{x:,.0f}<extra></extra>",
                )
            )
            fig_prod.update_layout(title="Net Revenue After Discount by Product", xaxis_title="PKR")
            st.plotly_chart(style_plotly_fig(fig_prod, 415), width="stretch")

        with col2:
            fig_scat = px.scatter(
                prod_df,
                x="units",
                y="net_revenue_pkr",
                size="orders",
                color="return_rate_pct",
                text="product_name",
                color_continuous_scale=[[0.0, "#334155"], [0.5, "#94A3B8"], [1.0, ACCENT]],
                title="Units Sold vs Net Revenue (Shaded by Return Rate %)",
                labels={"units": "Units Sold", "net_revenue_pkr": "Net Revenue (PKR)", "return_rate_pct": "Return %"},
            )
            fig_scat.update_traces(
                textposition="top center",
                textfont=dict(size=10, color=TEXT_PRIMARY),
                marker=dict(line=dict(color=BG_APP, width=1)),
            )
            st.plotly_chart(style_plotly_fig(fig_scat, 415), width="stretch")

        col3, col4 = st.columns(2)
        with col3:
            heat_piv = filtered_orders.pivot_table(
                index="city",
                columns="category",
                values="net_revenue_pkr",
                aggfunc="sum",
                fill_value=0,
            )
            fig_hm = px.imshow(
                heat_piv,
                text_auto=".2s",
                aspect="auto",
                color_continuous_scale=[[0.0, "#111318"], [0.5, "#334155"], [1.0, ACCENT]],
                title="City × Category Net Revenue Matrix (PKR)",
            )
            fig_hm.update_traces(textfont=dict(color=TEXT_PRIMARY, size=11))
            st.plotly_chart(style_plotly_fig(fig_hm, 345), width="stretch")

        with col4:
            disc_df = discount_impact(filtered_orders)
            disc_df["discount_tier"] = disc_df["discount_pct"].astype(int).astype(str) + "%"
            fig_disc = go.Figure()
            fig_disc.add_trace(
                go.Bar(
                    x=disc_df["discount_tier"],
                    y=disc_df["net_revenue_pkr"],
                    name="Net Revenue",
                    marker_color="#94A3B8",
                    text=disc_df["net_revenue_pkr"].map(lambda v: f"{v / 1e6:.1f}M"),
                    textposition="outside",
                    textfont=dict(color=TEXT_SECONDARY, size=10),
                )
            )
            fig_disc.add_trace(
                go.Bar(
                    x=disc_df["discount_tier"],
                    y=disc_df["discount_amount_pkr"],
                    name="Discount Given",
                    marker_color="#334155",
                )
            )
            fig_disc.update_layout(
                barmode="group",
                title="Net Revenue vs Discount Given by Tier",
                yaxis_title="PKR",
            )
            st.plotly_chart(style_plotly_fig(fig_disc, 345), width="stretch")

        col5, col6 = st.columns(2)
        with col5:
            status_df = (
                filtered_orders.groupby(["city", "status"], as_index=False)
                .size()
                .rename(columns={"size": "orders"})
            )
            fig_st = px.bar(
                status_df,
                x="city",
                y="orders",
                color="status",
                barmode="stack",
                color_discrete_map=STATUS_COLORS,
                title="Order Status Breakdown by City",
            )
            fig_st.update_traces(marker_line_color=BG_APP, marker_line_width=1)
            st.plotly_chart(style_plotly_fig(fig_st, 340), width="stretch")

        with col6:
            rs = prod_df.sort_values("return_rate_pct", ascending=False)
            worst_ret = rs["product_name"].iloc[0] if not rs.empty else ""
            fig_ret = go.Figure(
                go.Bar(
                    x=rs["product_name"],
                    y=rs["return_rate_pct"],
                    marker_color=[ACCENT if p == worst_ret else "#475569" for p in rs["product_name"]],
                    text=rs["return_rate_pct"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                    textfont=dict(color=TEXT_SECONDARY, size=9.5),
                )
            )
            fig_ret.update_layout(title="Return Rate (%) by Product", yaxis_title="Return %")
            fig_ret.update_xaxes(tickangle=-30)
            st.plotly_chart(style_plotly_fig(fig_ret, 340), width="stretch")

        st.markdown('<div class="section-title">Product Performance Ledger</div>', unsafe_allow_html=True)
        st.dataframe(
            prod_df[
                [
                    "product_name",
                    "category",
                    "price_pkr",
                    "orders",
                    "units",
                    "gross_revenue_pkr",
                    "discount_amount_pkr",
                    "net_revenue_pkr",
                    "avg_discount_pct",
                    "return_rate_pct",
                    "cancellation_rate_pct",
                ]
            ].style.format(
                {
                    "price_pkr": "PKR {:,.0f}",
                    "gross_revenue_pkr": "PKR {:,.0f}",
                    "discount_amount_pkr": "PKR {:,.0f}",
                    "net_revenue_pkr": "PKR {:,.0f}",
                    "avg_discount_pct": "{:.1f}%",
                    "return_rate_pct": "{:.2f}%",
                    "cancellation_rate_pct": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )

# ===========================================================================
# TAB 3: REVIEW CLASSIFIER
# ===========================================================================
with tab_classifier:
    top_l, top_r = st.columns([3.2, 1.1])
    with top_l:
        st.markdown('<div class="section-title">5-Category Review Classification & Triage</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Automated classification mapped directly to Knowledge Base policies and SLA playbooks.</div>',
            unsafe_allow_html=True,
        )
    with top_r:
        if not presenter_mode:
            st.download_button(
                label="Download CSV",
                data=classified_df.to_csv(index=False).encode("utf-8"),
                file_name="classified_reviews.csv",
                mime="text/csv",
                width="stretch",
            )
            if st.button("Regenerate CSV", width="stretch"):
                out_path = save_classified_reviews(classified_df, DEFAULT_OUTPUT_PATH)
                st.success(f"Saved {len(classified_df):,} rows to `{out_path.name}`.")

    with st.container(border=True):
        st.markdown('<div class="section-title" style="font-size:0.94rem;">Live Single-Review Classifier</div>', unsafe_allow_html=True)
        lc1, lc2 = st.columns([3.2, 1])
        with lc1:
            sample_text = st.text_input(
                "Review text",
                value="My earbuds stopped working after 3 days and my refund is still pending.",
                label_visibility="collapsed",
                placeholder="Paste any customer review to classify...",
            )
        with lc2:
            use_llm_cls = st.checkbox(
                "LLM Mode",
                value=bool(groq_api_key),
                disabled=not bool(groq_api_key),
                help="Uses structured LLM classification when enabled by backend configuration.",
            )
        run_cls = st.button("Classify Review", type="primary")
        if (run_cls or sample_text) and sample_text.strip():
            if use_llm_cls and groq_api_key:
                cls_res = classify_review_with_groq(sample_text, api_key=groq_api_key, model=selected_model)
            else:
                cls_res = classify_review_rule_based(sample_text)

            rc1, rc2, rc3, rc4 = st.columns(4)
            with rc1:
                render_kpi_card("Primary Category", cls_res["issue_category"], cls_res["classification_method"], highlight=True)
            with rc2:
                render_kpi_card("Confidence", f"{cls_res['confidence']:.0%}", "Classification score")
            with rc3:
                render_kpi_card("Severity", cls_res["severity"], f"Sentiment: {cls_res['sentiment']}")
            with rc4:
                render_kpi_card("Mapped Policy", cls_res["policy_source"], "SLA reference file")

            st.markdown(
                f"""
                <div class="surface-card" style="margin-top:0.6rem; border-left:2px solid {ACCENT};">
                    <span style="font-size:0.78rem; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:0.05em; font-weight:600;">Recommended SLA Action</span><br>
                    <span style="font-size:0.88rem; color:{TEXT_PRIMARY};">{cls_res['sla_action']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if cls_res.get("secondary_categories"):
                st.caption(f"Secondary signals detected: {', '.join(cls_res['secondary_categories'])}")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    summary_df = get_classification_summary(filtered_reviews)
    cc1, cc2 = st.columns([1, 1.35])
    with cc1:
        if not summary_df.empty:
            fig_rd = px.pie(
                summary_df,
                names="issue_category",
                values="count",
                hole=0.56,
                color="issue_category",
                color_discrete_map=CATEGORY_COLORS,
                title=f"Category Mix ({len(filtered_reviews):,} reviews)",
            )
            fig_rd.update_traces(
                textinfo="label+percent",
                textfont=dict(color=TEXT_PRIMARY, size=10.5),
                marker=dict(line=dict(color=BG_APP, width=2)),
            )
            fig_rd.update_layout(showlegend=False)
            st.plotly_chart(style_plotly_fig(fig_rd, 355), width="stretch")

    with cc2:
        city_iss = issue_breakdown_by_city(filtered_orders, classified_df)
        if not city_iss.empty:
            melt = city_iss.melt(
                id_vars=["city"],
                value_vars=["Product Defect", "Delivery Issue", "Billing Issue", "Fulfillment Issue"],
                var_name="Issue Type",
                value_name="Complaints",
            )
            fig_ci = px.bar(
                melt,
                x="city",
                y="Complaints",
                color="Issue Type",
                barmode="group",
                color_discrete_map=CATEGORY_COLORS,
                title="Complaint Distribution by City",
            )
            fig_ci.update_traces(marker_line_width=0)
            st.plotly_chart(style_plotly_fig(fig_ci, 355), width="stretch")

    cc3, cc4 = st.columns([1.15, 1])
    with cc3:
        pd_def = defect_rates_by_product(filtered_orders, classified_df)
        if not pd_def.empty:
            worst_p = pd_def["product_name"].iloc[0]
            fig_pd = go.Figure(
                go.Bar(
                    x=pd_def["product_name"],
                    y=pd_def["defect_rate_of_reviews_pct"],
                    marker_color=[ACCENT if p == worst_p else "#475569" for p in pd_def["product_name"]],
                    text=pd_def.apply(
                        lambda r: f"{r['defect_rate_of_reviews_pct']:.0f}% ({int(r['Product Defect'])})",
                        axis=1,
                    ),
                    textposition="outside",
                    textfont=dict(color=TEXT_SECONDARY, size=9.5),
                )
            )
            fig_pd.update_layout(
                title="Defect Rate by Product (% of Reviews & Count)",
                yaxis_title="Defect Rate (%)",
            )
            fig_pd.update_xaxes(tickangle=-30)
            st.plotly_chart(style_plotly_fig(fig_pd, 350), width="stretch")

    with cc4:
        phrase_cat = st.selectbox("Inspect Top Phrases", ["All"] + CATEGORIES)
        top_phrases = get_top_review_phrases(filtered_reviews, category=phrase_cat, top_n=8)
        if not top_phrases.empty:
            tp = top_phrases.sort_values("count", ascending=True)
            fig_ph = go.Figure(
                go.Bar(
                    x=tp["count"],
                    y=tp["review_text"],
                    orientation="h",
                    marker_color="#64748B",
                    text=tp["count"],
                    textposition="outside",
                    textfont=dict(color=TEXT_PRIMARY, size=10),
                )
            )
            fig_ph.update_layout(title=f"Recurring Reviews ({phrase_cat})", xaxis_title="Count")
            st.plotly_chart(style_plotly_fig(fig_ph, 315), width="stretch")

    st.markdown('<div class="section-title">Classified Reviews Ledger</div>', unsafe_allow_html=True)
    fc1, fc2 = st.columns([1.2, 2])
    with fc1:
        cat_filter = st.multiselect("Category Filter", CATEGORIES, default=CATEGORIES)
    with fc2:
        search_txt = st.text_input("Search reviews or Order ID", placeholder="e.g. refund, cracked, 2522")
    view_rev = filtered_reviews[filtered_reviews["issue_category"].isin(cat_filter)]
    if search_txt.strip():
        mask = (
            view_rev["review_text"].str.contains(search_txt, case=False, na=False)
            | view_rev["order_id"].astype(str).str.contains(search_txt, case=False, na=False)
        )
        view_rev = view_rev[mask]
    show_cols = [
        c
        for c in ["review_id", "order_id", "issue_category", "severity", "confidence", "policy_source", "city", "product_name", "review_text"]
        if c in view_rev.columns
    ]
    st.dataframe(view_rev[show_cols].head(500), width="stretch", hide_index=True)

# ===========================================================================
# TAB 4: POLICY RAG
# ===========================================================================
with tab_rag:
    r1, r2 = st.columns([3.2, 1.1])
    with r1:
        st.markdown('<div class="section-title">Policy Knowledge Base & Semantic RAG</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-sub">{rag_stats["num_documents"]} indexed policy documents · {rag_stats["num_chunks"]} vector chunks · Cosine similarity citations.</div>',
            unsafe_allow_html=True,
        )
    with r2:
        if not presenter_mode:
            if st.button("Rebuild Vector Index", width="stretch"):
                with st.spinner("Re-indexing Knowledge Base..."):
                    rag_engine.initialize(force_rebuild=True)
                    st.success("ChromaDB index rebuilt.")
                    st.rerun()

    if rag_stats.get("init_error"):
        st.warning(f"Fallback retrieval active: {rag_stats['init_error']}")

    st.caption("Quick Policy Queries")
    qp_cols = st.columns(4)
    quick_rag_qs = [
        "Can opened earbuds be returned for change of mind?",
        "Warranty for audio vs other products?",
        "Delivery SLA for Islamabad & Karachi?",
        "Report missing item or duplicate charge?",
    ]
    for col, q_txt in zip(qp_cols, quick_rag_qs):
        if col.button(q_txt, width="stretch", key=f"rag_q_{q_txt[:12]}"):
            st.session_state["rag_query_input"] = q_txt

    qc1, qc2, qc3 = st.columns([3, 1.15, 0.85])
    with qc1:
        rag_query = st.text_input(
            "Policy question",
            value=st.session_state.get("rag_query_input", ""),
            placeholder="e.g., What if a defective fan is reported after 10 days?",
            key="rag_box",
        )
    with qc2:
        pol_filter = st.selectbox("Policy File", options=["All"] + rag_stats["policy_files"])
    with qc3:
        top_k = st.slider("Top-K", min_value=1, max_value=6, value=3)

    if st.button("Search Policy & Cite Sources", type="primary") or (
        rag_query and st.session_state.get("rag_query_input") == rag_query
    ):
        if rag_query.strip():
            with st.spinner("Searching ChromaDB vector store..."):
                rag_res = rag_engine.answer_with_rag(
                    query=rag_query,
                    api_key=groq_api_key or None,
                    model=selected_model,
                    top_k=top_k,
                    policy_filter=pol_filter,
                )
            st.markdown('<div class="section-title" style="margin-top:0.6rem;">Grounded Answer</div>', unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown(rag_res["answer"])
            st.caption(
                f"Mode: {rag_res['mode']} · Cited files: {', '.join(rag_res['citations'])}"
            )
            st.markdown('<div class="section-title" style="margin-top:0.8rem;">Source Citations</div>', unsafe_allow_html=True)
            for ch in rag_res["chunks"]:
                score_pct = int(round(ch["similarity_score"] * 100))
                st.markdown(
                    f"""
                    <div class="cite-card">
                        <div class="cite-header">
                            <span>{ch['citation']} &nbsp;·&nbsp; {ch['policy_title']}</span>
                            <span class="score-badge">Similarity {score_pct}%</span>
                        </div>
                        <div style="font-size:0.88rem; color:#E2E8F0; line-height:1.5;">{ch['text']}</div>
                        <div style="font-size:0.72rem; color:{TEXT_MUTED}; margin-top:0.38rem;">Tags: {ch['topic_tags']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    with st.expander("Browse Knowledge Base Policy Files"):
        doc_tabs = st.tabs([d["source_file"] for d in rag_engine.documents])
        for dt, doc in zip(doc_tabs, rag_engine.documents):
            with dt:
                st.code(doc["text"], language="text")

# ===========================================================================
# TAB 5: MULTI-AGENT AI ASSISTANT
# ===========================================================================
with tab_agents:
    st.markdown('<div class="section-title">5-Agent Retail Intelligence Copilot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Manager Agent orchestrating Data Analyst, Classifier, Knowledge (RAG), and Recommender agents with verifiable traces and citations.</div>',
        unsafe_allow_html=True,
    )

    # Clean monochrome agent roster strip
    roster_cols = st.columns(5)
    roster = [
        ("Manager Agent", "Intent routing & synthesis"),
        ("Data Analyst", "Pandas KPIs & charts"),
        ("Classifier Agent", "5-class review triage"),
        ("Knowledge Agent", "ChromaDB policy RAG"),
        ("Recommender", "P0/P1/P2 action plans"),
    ]
    for col, (name, desc) in zip(roster_cols, roster):
        col.markdown(
            f'<div class="roster-card"><div class="roster-name">{name}</div><div class="roster-role">{desc}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)
    st.caption("One-Click Demo Scenarios")

    demo_cols = st.columns(len(DEMO_SCENARIOS))
    queued_prompt: str | None = None
    for col, sc in zip(demo_cols, DEMO_SCENARIOS):
        if col.button(sc["label"], width="stretch", key=f"demo_{sc['label']}"):
            queued_prompt = sc["prompt"]

    if "agent_history" not in st.session_state:
        st.session_state["agent_history"] = []

    if st.session_state["agent_history"]:
        _, clr_col = st.columns([5.2, 0.9])
        with clr_col:
            if st.button("Clear Chat", width="stretch"):
                st.session_state["agent_history"] = []
                st.rerun()

    for turn in st.session_state["agent_history"]:
        with st.chat_message("user"):
            st.markdown(turn["query"])
        with st.chat_message("assistant"):
            res = turn["result"]
            st.markdown(res["final_answer"])

            if res.get("chart_specs"):
                for spec in res["chart_specs"]:
                    render_agent_chart(spec)

            if res.get("recommendations"):
                with st.expander(f"Structured Action Plan ({len(res['recommendations'])} items)", expanded=False):
                    for rec in res["recommendations"]:
                        p_cls = rec["priority"].lower()
                        st.markdown(
                            f"""
                            <div class="rec-card">
                                <div><span class="priority-badge {p_cls}">{rec['priority']}</span><b style="color:{TEXT_PRIMARY};">{rec['area']}</b></div>
                                <div style="margin-top:0.35rem; font-size:0.88rem; color:#E2E8F0; line-height:1.45;">{rec['action']}</div>
                                <div style="margin-top:0.32rem; font-size:0.75rem; color:{TEXT_SECONDARY};">
                                    <b>Policy:</b> {rec['policy_basis']} &nbsp;·&nbsp; <b>Impact:</b> {rec['expected_impact']} &nbsp;·&nbsp; <b>Owner:</b> {rec['owner']}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            if res.get("citations"):
                unique_cites = sorted(set(c["source_file"] for c in res["citations"]))
                st.caption("Citations: " + " · ".join(unique_cites))

            if not presenter_mode:
                with st.expander(f"Execution Trace · {len(res['trace'])} agents · {res['total_latency_ms']} ms · {res['mode']}"):
                    for step in res["trace"]:
                        tools_txt = ", ".join(step["tools_used"])
                        st.markdown(
                            f"""
                            <div class="trace-card">
                                <div style="display:flex; justify-content:space-between; font-size:0.82rem;">
                                    <span><b style="color:{TEXT_PRIMARY};">{step['agent_name']}</b> <span style="color:{TEXT_MUTED};">— {step['role']}</span></span>
                                    <span style="font-weight:600; color:{ACCENT}; font-variant-numeric:tabular-nums;">{step['latency_ms']} ms</span>
                                </div>
                                <div style="font-size:0.83rem; color:#CBD5E1; margin-top:0.25rem;">{step['summary']}</div>
                                <div style="font-size:0.72rem; color:{TEXT_MUTED}; margin-top:0.2rem;">Tools: {tools_txt}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    user_input = st.chat_input("Ask about net revenue, product defects, city delivery SLAs, or policies...")
    active_prompt = queued_prompt or user_input

    if active_prompt:
        agent_sys = RetailMultiAgentSystem(
            orders_df=bundle.orders,
            products_df=bundle.products,
            classified_reviews_df=classified_df,
            rag_engine=rag_engine,
            cleaning_report=bundle.cleaning_report,
        )
        with st.spinner("Coordinating multi-agent workflow..."):
            result = agent_sys.run(
                query=active_prompt,
                api_key=groq_api_key or None,
                model=selected_model,
            )
        st.session_state["agent_history"].append(
            {
                "query": active_prompt,
                "result": {
                    "final_answer": result.final_answer,
                    "agents_invoked": result.agents_invoked,
                    "trace": [t.to_dict() for t in result.trace],
                    "citations": result.citations,
                    "recommendations": result.recommendations,
                    "chart_specs": result.chart_specs,
                    "mode": result.mode,
                    "total_latency_ms": result.total_latency_ms,
                },
            }
        )
        st.rerun()
