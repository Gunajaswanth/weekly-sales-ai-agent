"""
Weekly Sales AI Agent — Streamlit entry point.

Upload a Bottle POS CSV → auto-map columns → clean data → compute metrics
→ AI recommendations → download PDF report.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Ensure src/ is on the path when run from project root
sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()

from src.loader import (
    CANONICAL_COLUMNS,
    auto_map_columns,
    apply_mapping,
    get_unmapped_columns,
    get_missing_canonicals,
    validate_required_columns,
    load_csv,
    ingest,
)
from src.cleaner import clean, add_week_column, extract_inventory_signals, extract_return_signals
from src.metrics import compute_all
from src.ai_agent import run_agent
from src.report import generate_pdf
from src.confidence import confidence_summary

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Weekly Sales AI Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  [data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 700; }
  .stAlert { border-radius: 8px; }
  .metric-card {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 16px; text-align: center;
  }
  div[data-testid="stTabs"] button { font-size: 0.95rem; font-weight: 600; }
  .flag-critical { color: #dc2626; font-weight: 700; }
  .flag-high { color: #ea580c; font-weight: 600; }
  .flag-medium { color: #d97706; }
  .flag-ok { color: #16a34a; }
  .action-reorder { color: #14532d; font-weight: 700; }
  .action-verify-possible { color: #713f12; font-weight: 600; }
  .action-verify-only { color: #7f1d1d; font-weight: 600; }
  .urgency-high { color: #7f1d1d; font-weight: 700; }
  .urgency-medium { color: #7c2d12; font-weight: 600; }
  .urgency-low { color: #713f12; }
  /* Priority Engine cards */
  .pe-card {
    border: 1px solid #e2e8f0; border-radius: 12px;
    padding: 16px 20px; margin-bottom: 10px;
    background: #ffffff; box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    display: flex; align-items: flex-start; gap: 16px;
  }
  .pe-rank {
    min-width: 54px; text-align: center; padding-top: 2px; flex-shrink: 0;
  }
  .pe-rank-num { font-size: 1.6rem; font-weight: 900; color: #1e40af; line-height: 1.1; }
  .pe-score-bar-bg {
    background: #dbeafe; border-radius: 4px; height: 5px; margin: 4px 0 2px;
  }
  .pe-score-bar-fill { background: #2563eb; border-radius: 4px; height: 5px; }
  .pe-score-label { font-size: 0.7rem; color: #64748b; font-weight: 600; }
  .pe-body { flex: 1; min-width: 0; }
  .pe-name { font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: 7px; }
  .pe-badges { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
  .pe-badge {
    padding: 2px 9px; border-radius: 5px; font-size: 0.75rem;
    font-weight: 700; letter-spacing: 0.02em; white-space: nowrap;
  }
  .badge-reorder    { background: #dcfce7; color: #14532d; }
  .badge-verify-pos { background: #fef3c7; color: #92400e; }
  .badge-verify-only{ background: #fee2e2; color: #991b1b; }
  .badge-urg-high   { background: #fecaca; color: #7f1d1d; }
  .badge-urg-med    { background: #fed7aa; color: #7c2d12; }
  .badge-urg-low    { background: #fef9c3; color: #713f12; }
  .badge-conf-high  { background: #dcfce7; color: #166534; }
  .badge-conf-med   { background: #fef9c3; color: #854d0e; }
  .badge-conf-low   { background: #fee2e2; color: #991b1b; }
  .pe-reason { font-size: 0.85rem; color: #475569; line-height: 1.45; margin-bottom: 5px; }
  .pe-impact { font-size: 0.78rem; color: #64748b; }
  .pe-impact strong { color: #1e293b; }
  /* Impact Engine chips */
  .impact-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 7px; margin: 7px 0 4px;
    font-size: 0.88rem; font-weight: 600; line-height: 1.3;
  }
  .impact-red    { background: #fee2e2; color: #7f1d1d; border: 1px solid #fca5a5; }
  .impact-blue   { background: #dbeafe; color: #1e3a8a; border: 1px solid #93c5fd; }
  .impact-amber  { background: #fef3c7; color: #78350f; border: 1px solid #fcd34d; }
  .impact-orange { background: #fff7ed; color: #7c2d12; border: 1px solid #fed7aa; }
  .impact-value  { font-size: 1.05rem; font-weight: 800; }
  .impact-note   { font-size: 0.78rem; font-weight: 400; opacity: 0.75; margin-left: 4px; }
  /* Impact basis explanation line (sits below the chip) */
  .impact-basis  {
    font-size: 0.73rem; color: #64748b; font-style: italic;
    margin: 1px 0 5px 2px; line-height: 1.4;
  }
  /* Impact confidence badges (separate from inventory confidence) */
  .badge-ic-high { background: #0f766e; color: #f0fdfa; }
  .badge-ic-med  { background: #b45309; color: #fffbeb; }
  .badge-ic-low  { background: #64748b; color: #f8fafc; }
  /* Action window badges */
  .badge-win-immediate { background: #dc2626; color: #ffffff; font-weight: 800; }
  .badge-win-thisweek  { background: #f59e0b; color: #1c1917; font-weight: 700; }
  .badge-win-monitor   { background: #94a3b8; color: #1e293b; font-weight: 600; }
  /* Do These First / Next Priority section headers */
  .section-header-dtf {
    font-size: 1.0rem; font-weight: 800; color: #dc2626;
    letter-spacing: 0.04em; text-transform: uppercase;
    margin: 14px 0 6px; padding: 6px 12px;
    border-left: 4px solid #dc2626; background: #fff1f2; border-radius: 0 6px 6px 0;
  }
  .section-header-np {
    font-size: 1.0rem; font-weight: 700; color: #1d4ed8;
    letter-spacing: 0.04em; text-transform: uppercase;
    margin: 18px 0 6px; padding: 6px 12px;
    border-left: 4px solid #3b82f6; background: #eff6ff; border-radius: 0 6px 6px 0;
  }
  /* Repeat issue badge */
  .badge-repeat { background: #7c3aed; color: #f5f3ff; font-weight: 700; }
  /* Store summary banner */
  .store-summary {
    background: #f0f9ff; border: 1px solid #bae6fd;
    border-radius: 8px; padding: 10px 16px;
    font-size: 0.92rem; color: #0c4a6e; line-height: 1.5;
    margin-bottom: 10px;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📊 Weekly Sales Agent")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload Bottle POS CSV",
        type=["csv"],
        help="Export your sales data from Bottle POS as a CSV file.",
    )

    use_sample = st.checkbox(
        "Use sample data (for demo)",
        value=not bool(uploaded_file),
    )

    st.markdown("---")
    st.subheader("OpenAI Settings")

    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Needed for AI recommendations. Leave blank to skip AI analysis.",
    )

    store_name = st.text_input(
        "Store Name",
        value=os.getenv("STORE_NAME", "My Bottle Shop"),
    )

    st.markdown("---")
    st.subheader("⚙️ Impact Engine")

    days_horizon = st.slider(
        "Stockout horizon (days)",
        min_value=3,
        max_value=30,
        value=7,
        step=1,
        help=(
            "Forward-looking window for Revenue / Profit at Risk estimates. "
            "Set this to your typical supplier lead time. "
            "Shorter = conservative; longer = worst-case exposure."
        ),
    )
    st.caption(
        f"Impact estimates show potential loss if a fast-selling item "
        f"stocks out for **{days_horizon} day{'s' if days_horizon != 1 else ''}**."
    )

    st.markdown("---")
    run_ai = st.button(
        "🤖 Generate AI Recommendations",
        disabled=(not openai_key),
        use_container_width=True,
        help="Requires an OpenAI API key.",
    )

    if not openai_key:
        st.caption("Enter an API key above to enable AI recommendations.")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_and_clean(
    raw_bytes: bytes | None,
    use_sample: bool,
    user_overrides: dict,
) -> tuple[pd.DataFrame, dict, list[str], list[str], dict, dict]:
    """Cached ingestion pipeline.

    Returns:
        (clean_df, mapping, warnings, raw_columns,
         negative_inventory_counts, return_counts)

        negative_inventory_counts: {item_name: count} where current_stock < 0
        return_counts:             {item_name: count} where units_sold < 0
    """
    source = raw_bytes if raw_bytes else str(Path(__file__).parent / "data" / "sample.csv")
    raw_df = load_csv(source)
    raw_columns = list(raw_df.columns)
    mapping = auto_map_columns(raw_columns)
    mapping.update(user_overrides)

    load_warnings: list[str] = []
    missing_req = validate_required_columns(mapping)
    if missing_req:
        load_warnings.append(
            f"Required columns not yet mapped: {', '.join(missing_req)}"
        )

    mapped_df = apply_mapping(raw_df, mapping)

    # Extract both signal types BEFORE clean() drops their source rows
    negative_inventory_counts = extract_inventory_signals(mapped_df)
    return_counts = extract_return_signals(mapped_df)

    clean_df, clean_warnings = clean(mapped_df)
    clean_df = add_week_column(clean_df)

    return (
        clean_df, mapping, load_warnings + clean_warnings,
        raw_columns, negative_inventory_counts, return_counts,
    )


# Determine source bytes
raw_bytes: bytes | None = None
if uploaded_file is not None:
    raw_bytes = uploaded_file.read()
elif not use_sample:
    st.info("Upload a CSV file or enable 'Use sample data' to get started.")
    st.stop()

# Column override state — reset on new upload
file_key = uploaded_file.name if uploaded_file else "__sample__"
if st.session_state.get("_file_key") != file_key:
    st.session_state["_file_key"] = file_key
    st.session_state["col_overrides"] = {}

# ---------------------------------------------------------------------------
# Column mapping override UI
# ---------------------------------------------------------------------------

# Quick pre-load to detect unmapped columns
_source_tmp = raw_bytes if raw_bytes else str(Path(__file__).parent / "data" / "sample.csv")
_raw_df_tmp = load_csv(_source_tmp)
_auto_map_tmp = auto_map_columns(list(_raw_df_tmp.columns))
_unmapped = get_unmapped_columns(list(_raw_df_tmp.columns), _auto_map_tmp)
_missing_canonicals = get_missing_canonicals(_auto_map_tmp)

if _unmapped and _missing_canonicals:
    with st.expander("⚠️ Manual Column Mapping Required", expanded=True):
        st.markdown(
            "Some columns could not be auto-mapped. "
            "Assign them below (or leave as 'Skip')."
        )
        overrides: dict[str, str] = {}
        options = ["Skip"] + CANONICAL_COLUMNS
        cols = st.columns(min(3, len(_unmapped)))
        for i, raw_col in enumerate(_unmapped):
            with cols[i % len(cols)]:
                chosen = st.selectbox(
                    f"`{raw_col}`",
                    options=options,
                    key=f"map_{raw_col}",
                )
                if chosen != "Skip":
                    overrides[raw_col] = chosen
        st.session_state["col_overrides"] = overrides

user_overrides = st.session_state.get("col_overrides", {})

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------

with st.spinner("Loading and processing data…"):
    try:
        df, mapping, warnings, raw_columns, negative_inventory_counts, return_counts = _load_and_clean(
            raw_bytes, use_sample, user_overrides
        )
    except Exception as exc:
        st.error(f"Failed to process CSV: {exc}")
        st.stop()

if df.empty:
    st.error(
        "No usable data after cleaning. "
        "Check that your CSV has date, item name, units sold, and price columns."
    )
    st.stop()

# Show pipeline warnings
for w in warnings:
    st.warning(w)

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------

with st.spinner("Computing metrics…"):
    metrics = compute_all(
        df,
        negative_inventory_counts=negative_inventory_counts,
        return_counts=return_counts,
        days_horizon=days_horizon,
    )

kpis = metrics["kpis"]

# ---------------------------------------------------------------------------
# Repeat issue tracking (session-based historical count)
# ---------------------------------------------------------------------------
# Each time a new file is loaded we record which items appeared in top_actions.
# repeat_issue_count[item] = number of distinct file keys it has appeared in.

if "_action_history" not in st.session_state:
    st.session_state["_action_history"] = {}   # {item_name: set[file_key]}

_top_items: set[str] = set()
_ta_hist: pd.DataFrame = metrics.get("top_actions", pd.DataFrame())
if not _ta_hist.empty and "item_name" in _ta_hist.columns:
    _top_items = set(_ta_hist["item_name"].dropna().tolist())

# Only update history when the file changes (not on every Streamlit re-render)
_prev_file_recorded = st.session_state.get("_history_file_key")
if _prev_file_recorded != file_key:
    st.session_state["_history_file_key"] = file_key
    for _item in _top_items:
        st.session_state["_action_history"].setdefault(_item, set()).add(file_key)

repeat_issue_counts: dict[str, int] = {
    item: len(keys)
    for item, keys in st.session_state["_action_history"].items()
}

# ---------------------------------------------------------------------------
# AI recommendations (triggered by sidebar button)
# ---------------------------------------------------------------------------

if "ai_result" not in st.session_state:
    st.session_state["ai_result"] = None

if run_ai and openai_key:
    with st.spinner("Calling GPT-4o… this may take ~15 seconds…"):
        result = run_agent(metrics, api_key=openai_key, store_name=store_name)
        st.session_state["ai_result"] = result
        if result["error"]:
            st.error(f"AI Error: {result['error']}")
        else:
            st.success("AI recommendations generated!")

ai_result = st.session_state.get("ai_result")

# ---------------------------------------------------------------------------
# Main area — page header
# ---------------------------------------------------------------------------

st.title(f"📊 {store_name} — Weekly Sales Report")
st.caption(
    f"Period: **{kpis.get('date_from')}** to **{kpis.get('date_to')}** "
    f"({kpis.get('days_in_period')} days) &nbsp;|&nbsp; "
    f"{len(df):,} transaction rows"
)

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Revenue", f"${kpis['total_revenue']:,.0f}")
k2.metric("Units Sold", f"{kpis['total_units']:,}")
k3.metric("Unique Items", kpis["unique_items"])
k4.metric(
    "Avg Margin",
    f"{kpis['avg_margin_pct']:.1f}%" if kpis.get("avg_margin_pct") is not None else "N/A",
)
k5.metric("Top Category", kpis.get("top_category", "N/A"))

st.markdown("---")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_priority, tab_overview, tab_top, tab_restock, tab_slow, tab_margin, tab_category, tab_confidence, tab_ai, tab_raw = st.tabs([
    "🎯 Priority Actions",
    "📈 Overview",
    "🏆 Top Performers",
    "🔔 Restock Alerts",
    "🐢 Slow Movers",
    "💰 Margin",
    "🗂️ Categories",
    "🔎 Inventory Confidence",
    "🤖 AI Recommendations",
    "🔍 Raw Data",
])


# ---- Priority Actions tab -----------------------------------------------
with tab_priority:
    top_actions_df: pd.DataFrame  = metrics.get("top_actions",    pd.DataFrame())
    do_these_first_df: pd.DataFrame = metrics.get("do_these_first", pd.DataFrame())
    next_priority_df: pd.DataFrame  = metrics.get("next_priority",  pd.DataFrame())
    store_summary_txt: str          = metrics.get("store_summary",  "")

    if top_actions_df.empty:
        st.info("No priority actions available. Upload a CSV with sales data to generate recommendations.")
    else:
        st.subheader("🎯 Top 10 Actions This Week")
        st.caption(
            "Items ranked by **priority score** — a weighted combination of urgency level (35 %), "
            "revenue contribution (30 %), action type (20 %), and confidence level (15 %). "
            "Act on higher-ranked items first."
        )

        # ---- Store-level summary line -------------------------------------
        if store_summary_txt:
            st.markdown(
                f'<div class="store-summary">📌 {store_summary_txt}</div>',
                unsafe_allow_html=True,
            )

        # ---- Row 1: Action-type breakdown ----------------------------------
        pa1, pa2, pa3, pa4, pa5 = st.columns(5)
        n_reorder  = int((top_actions_df.get("action_type", pd.Series()) == "REORDER").sum())
        n_verify   = int(
            top_actions_df["action_type"].str.contains("VERIFY", na=False).sum()
            if "action_type" in top_actions_df.columns else 0
        )
        n_high_urg  = int((top_actions_df.get("urgency_level", pd.Series()) == "High").sum())
        n_immediate = int(
            (top_actions_df["action_window"] == "Immediate").sum()
            if "action_window" in top_actions_df.columns else 0
        )
        n_high_conf = int(
            (top_actions_df.get("impact_confidence", pd.Series()) == "High").sum()
            if "impact_confidence" in top_actions_df.columns else 0
        )
        pa1.metric("Total Actions", len(top_actions_df))
        pa2.metric("Immediate",     n_immediate, help="High urgency + financial impact — act today")
        pa3.metric("Reorder Now",   n_reorder,   help="Items with REORDER action type")
        pa4.metric("Verify First",  n_verify,    help="Items requiring stock verification before ordering")
        pa5.metric(
            "High-Confidence Est.",
            n_high_conf,
            help="Impact estimates backed by both price and cost data (profit-based)",
        )

        # ---- Row 2: Store-level financial exposure -------------------------
        imp_sum   = metrics.get("impact_summary", {})
        horizon_d = imp_sum.get("days_horizon", days_horizon)

        st.markdown(
            f"<div style='font-size:0.78rem; color:#64748b; margin:-4px 0 6px;'>"
            f"Store-wide impact across all restock alert items · "
            f"<strong>{horizon_d}-day stockout horizon</strong></div>",
            unsafe_allow_html=True,
        )
        im1, im2, im3, im4 = st.columns(4)
        im1.metric(
            "💸 Money Lost",
            f"${imp_sum.get('total_money_lost', 0):,.0f}",
            help="Items actively selling below cost — immediate margin loss",
            delta_color="inverse",
        )
        im2.metric(
            "⚠️ Revenue/Profit at Risk",
            f"${imp_sum.get('total_at_risk', 0):,.0f}",
            help=f"Est. exposure if fast-moving items stock out ({horizon_d}-day window)",
            delta_color="inverse",
        )
        im3.metric(
            "⚙️ Operational Risk",
            imp_sum.get("n_operational_risk", 0),
            help="Low-confidence items — physical count required before ordering",
        )
        im4.metric(
            "🔍 Data Quality Issues",
            imp_sum.get("n_data_quality", 0),
            help="Slow-moving items with unverified stock data",
        )

        st.markdown("---")

        # ---- Helper: build badge HTML --------------------------------------
        def _action_badge(val: str) -> str:
            v = str(val)
            if v == "REORDER":
                return f'<span class="pe-badge badge-reorder">{v}</span>'
            if "POSSIBLE" in v:
                return f'<span class="pe-badge badge-verify-pos">{v}</span>'
            return f'<span class="pe-badge badge-verify-only">{v}</span>'

        def _urg_badge(val: str) -> str:
            v = str(val)
            cls = {"High": "badge-urg-high", "Medium": "badge-urg-med", "Low": "badge-urg-low"}.get(v, "badge-urg-med")
            return f'<span class="pe-badge {cls}">URGENCY: {v.upper()}</span>'

        def _conf_badge(val: str) -> str:
            v = str(val)
            cls = {"High": "badge-conf-high", "Medium": "badge-conf-med", "Low": "badge-conf-low"}.get(v, "badge-conf-med")
            return f'<span class="pe-badge {cls}">CONFIDENCE: {v.upper()}</span>'

        def _imp_conf_badge(val: str) -> str:
            v = str(val)
            cls = {
                "High":   "badge-ic-high",
                "Medium": "badge-ic-med",
                "Low":    "badge-ic-low",
            }.get(v, "badge-ic-low")
            return f'<span class="pe-badge {cls}">EST: {v.upper()}</span>'

        def _action_window_badge(val: str) -> str:
            v = str(val)
            cls = {
                "Immediate": "badge-win-immediate",
                "This Week": "badge-win-thisweek",
                "Monitor":   "badge-win-monitor",
            }.get(v, "badge-win-monitor")
            icon = {"Immediate": "🚨", "This Week": "📅", "Monitor": "👁"}.get(v, "")
            return f'<span class="pe-badge {cls}">{icon} {v.upper()}</span>'

        def _repeat_badge(item_name: str) -> str:
            count = repeat_issue_counts.get(item_name, 0)
            if count <= 1:
                return ""
            return (
                f'<span class="pe-badge badge-repeat" '
                f'title="Appeared in top actions {count}× this session">'
                f'🔁 ×{count}</span>'
            )

        # ---- Impact chip builder -------------------------------------------
        def _impact_chip(label: str, value, basis: str = "", eff_value=None) -> str:
            label_str = str(label) if label not in (None, "nan", "") else "Unknown"
            css_class = {
                "Revenue at Risk":          "impact-red",
                "Profit at Risk":           "impact-red",
                "Money Lost":               "impact-red",
                "Potential Revenue at Risk":"impact-orange",
                "Revenue Opportunity":      "impact-blue",
                "Operational Risk":         "impact-amber",
                "Data Quality Issue":       "impact-amber",
                "Cash Locked":              "impact-amber",
            }.get(label_str, "impact-amber")

            icon = {
                "Revenue at Risk":          "⚠️",
                "Profit at Risk":           "⚠️",
                "Money Lost":               "🔴",
                "Potential Revenue at Risk":"🟠",
                "Revenue Opportunity":      "💡",
                "Operational Risk":         "⚙️",
                "Data Quality Issue":       "🔍",
                "Cash Locked":              "🔒",
            }.get(label_str, "📊")

            try:
                val_f      = float(value)
                is_numeric = not pd.isna(val_f) and val_f > 0
            except (TypeError, ValueError):
                is_numeric = False

            val_html = (
                f'<span class="impact-value">${val_f:,.0f}</span>'
                if is_numeric else ""
            )

            # Effective impact (risk-adjusted) shown as a smaller annotation
            eff_html = ""
            try:
                eff_f = float(eff_value)
                if not pd.isna(eff_f) and eff_f > 0 and is_numeric and abs(eff_f - val_f) > 0.5:
                    eff_html = f'<span class="impact-note">(adj. ${eff_f:,.0f})</span>'
            except (TypeError, ValueError):
                pass

            basis_clean = str(basis) if basis not in (None, "nan", "") else ""
            basis_html  = (
                f'<div class="impact-basis">{basis_clean}</div>'
                if basis_clean
                else '<div class="impact-basis">No monetary estimate — see reason below</div>'
            )

            return (
                f'<div class="impact-chip {css_class}">'
                f'{icon}&nbsp;<strong>{label_str}:</strong>&nbsp;{val_html}{eff_html}'
                f'</div>'
                f'{basis_html}'
            )

        # ---- Single card renderer -----------------------------------------
        def _render_card(rank_display: int, row: pd.Series) -> None:
            score      = float(row.get("priority_score", 0))
            score_int  = int(round(score * 100))
            score_pct  = f"{score_int}%"
            name       = str(row.get("item_name", "Unknown"))
            action     = str(row.get("action_type", "—"))
            urgency    = str(row.get("urgency_level", "—"))
            confidence = str(row.get("confidence_level", "—"))
            imp_conf   = str(row.get("impact_confidence", "Low"))
            reason     = str(row.get("recommended_action", ""))
            velocity   = float(row.get("daily_velocity", 0))
            imp_label  = row.get("impact_label", None)
            imp_value  = row.get("impact_value", None)
            imp_basis  = str(row.get("impact_basis", ""))
            eff_value  = row.get("effective_impact", None)
            win_val    = str(row.get("action_window", "Monitor"))

            category_str = ""
            if "category" in row and str(row["category"]) not in ("nan", "None", ""):
                category_str = f' &nbsp;·&nbsp; <span style="color:#64748b;">{row["category"]}</span>'

            velocity_str = f'<span style="font-size:0.78rem; color:#64748b;">📈 {velocity:.1f} units/day</span>'

            card_html = f"""
<div class="pe-card">
  <div class="pe-rank">
    <div class="pe-rank-num">#{rank_display}</div>
    <div class="pe-score-bar-bg">
      <div class="pe-score-bar-fill" style="width:{score_pct};"></div>
    </div>
    <div class="pe-score-label">{score_int}/100</div>
  </div>
  <div class="pe-body">
    <div class="pe-name">{name}{category_str}</div>
    <div class="pe-badges">
      {_action_window_badge(win_val)}
      {_action_badge(action)}
      {_urg_badge(urgency)}
      {_conf_badge(confidence)}
      {_imp_conf_badge(imp_conf)}
      {_repeat_badge(name)}
    </div>
    {_impact_chip(imp_label, imp_value, imp_basis, eff_value)}
    <div class="pe-reason" style="margin-top:6px;">{reason}</div>
    <div style="margin-top:4px;">{velocity_str}</div>
  </div>
</div>"""
            st.markdown(card_html, unsafe_allow_html=True)

        # ---- DO THESE FIRST (top 3) ----------------------------------------
        if not do_these_first_df.empty:
            st.markdown(
                '<div class="section-header-dtf">🔥 Do These First</div>',
                unsafe_allow_html=True,
            )
            for i, (_, row) in enumerate(do_these_first_df.iterrows()):
                _render_card(i + 1, row)

        # ---- NEXT PRIORITY (items 4–10) ------------------------------------
        if not next_priority_df.empty:
            st.markdown(
                '<div class="section-header-np">📋 Next Priority</div>',
                unsafe_allow_html=True,
            )
            for i, (_, row) in enumerate(next_priority_df.iterrows()):
                _render_card(i + 4, row)

        st.markdown("---")
        st.caption(
            f"**Impact Engine v2** · {days_horizon}-day stockout horizon (adjust in sidebar)  \n"
            "🔴 **Revenue / Profit at Risk** — est. loss if item stocks out (profit-based when cost available); "
            "🔴 **Money Lost** — currently selling below cost; "
            "🟠 **Potential Revenue at Risk** — fast-moving VERIFY item, stock data unconfirmed; "
            "🔍 **Data Quality Issue** — slow-moving VERIFY item, monetary estimate not reliable; "
            "⚙️ **Operational Risk** — Low confidence, physical count required.  \n"
            "**Action Window:** 🚨 Immediate = High urgency + financial impact; "
            "📅 This Week = medium/moderate items; "
            "👁 Monitor = low urgency or data quality issues.  \n"
            "**adj.** — effective impact (impact value × confidence multiplier: High=1.0 / Medium=0.7 / Low=0.3).  \n"
            "**EST badge** — estimate confidence: "
            "🟢 High = profit-based (cost + price data); "
            "🟡 Medium = revenue-based (no cost data); "
            "⬛ Low = data quality prevents reliable estimate.  \n"
            "**🔁 ×N** — item appeared in top actions N times across this session's data loads.  \n"
            "Velocity capped at 95th percentile to resist bulk-order outliers.  \n"
            "**Priority Score:** 0.35 × urgency + 0.30 × revenue + 0.20 × action_type + 0.15 × confidence"
        )


# ---- Overview tab -------------------------------------------------------
with tab_overview:
    st.subheader("Revenue by Category")
    cat_df: pd.DataFrame = metrics["category_breakdown"]
    if not cat_df.empty and "total_sales" in cat_df.columns:
        import plotly.express as px

        fig = px.bar(
            cat_df.sort_values("total_sales"),
            x="total_sales",
            y="category",
            orientation="h",
            color="total_sales",
            color_continuous_scale="Blues",
            labels={"total_sales": "Revenue ($)", "category": "Category"},
            text_auto=".2s",
        )
        fig.update_layout(
            coloraxis_showscale=False,
            margin=dict(l=0, r=0, t=20, b=0),
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

    wow_df: pd.DataFrame | None = metrics.get("week_over_week")
    if wow_df is not None and not wow_df.empty:
        st.subheader("Week-over-Week Revenue")
        fig2 = px.line(
            wow_df,
            x="year_week",
            y="total_revenue",
            markers=True,
            labels={"year_week": "Week", "total_revenue": "Revenue ($)"},
        )
        fig2.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=280)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Upload multiple weeks of data to see week-over-week trends.")

    st.subheader("Daily Sales")
    if "date" in df.columns:
        daily = df.groupby("date")["total_sales"].sum().reset_index()
        fig3 = px.area(
            daily, x="date", y="total_sales",
            labels={"date": "Date", "total_sales": "Revenue ($)"},
        )
        fig3.update_layout(margin=dict(l=0, r=0, t=20, b=0), height=260)
        st.plotly_chart(fig3, use_container_width=True)


# ---- Top Performers tab -------------------------------------------------
with tab_top:
    top_df: pd.DataFrame = metrics["top_performers"]
    if top_df.empty:
        st.info("No top performer data available.")
    else:
        import plotly.express as px

        st.subheader("Top 10 by Revenue")
        fig = px.bar(
            top_df.sort_values("total_sales"),
            x="total_sales",
            y="item_name",
            orientation="h",
            color="total_sales",
            color_continuous_scale="Blues",
            text_auto=".2s",
            labels={"total_sales": "Revenue ($)", "item_name": "Item"},
        )
        fig.update_layout(
            coloraxis_showscale=False,
            margin=dict(l=0, r=0, t=20, b=0),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            top_df.style.format({
                "total_sales": "${:,.2f}",
                "units_sold": "{:,.0f}",
                "avg_price": "${:,.2f}",
                "avg_margin_pct": "{:.1f}%",
            }, na_rep="—"),
            use_container_width=True,
        )


# ---- Restock Alerts tab -------------------------------------------------
with tab_restock:
    restock_df: pd.DataFrame = metrics["restock_alerts"]
    if restock_df.empty:
        st.info("No restock alerts.")
    else:
        st.subheader(f"Items Requiring Restock ({len(restock_df)} items)")

        def _urgency_bg(val: str) -> str:
            """Color for existing 'urgency' column (Critical / High / Medium)."""
            return {
                "Critical": "background-color:#fee2e2",
                "High": "background-color:#ffedd5",
                "Medium": "background-color:#fef9c3",
            }.get(str(val), "")

        def _urgency_level_bg(val: str) -> str:
            """Color for new 'urgency_level' column (High / Medium / Low)."""
            return {
                "High": "background-color:#fecaca; color:#7f1d1d; font-weight:700",
                "Medium": "background-color:#fed7aa; color:#7c2d12; font-weight:600",
                "Low": "background-color:#fef9c3; color:#713f12",
            }.get(str(val), "")

        def _confidence_bg(val: str) -> str:
            return {
                "High": "background-color:#dcfce7; color:#166534; font-weight:600",
                "Medium": "background-color:#fef9c3; color:#854d0e; font-weight:600",
                "Low": "background-color:#fee2e2; color:#991b1b; font-weight:600",
            }.get(str(val), "")

        def _action_type_bg(val: str) -> str:
            """Color for 'action_type' column."""
            v = str(val)
            if v == "REORDER":
                return "background-color:#dcfce7; color:#14532d; font-weight:700"
            if "VERIFY + POSSIBLE" in v:
                return "background-color:#fef9c3; color:#713f12; font-weight:600"
            if v == "VERIFY ONLY":
                return "background-color:#fee2e2; color:#7f1d1d; font-weight:600"
            return ""

        def _action_window_bg(val: str) -> str:
            """Color for 'action_window' column."""
            return {
                "Immediate": "background-color:#fee2e2; color:#7f1d1d; font-weight:800",
                "This Week": "background-color:#fef9c3; color:#78350f; font-weight:700",
                "Monitor":   "background-color:#f1f5f9; color:#475569",
            }.get(str(val), "")

        def _priority_score_bg(val: str) -> str:
            """Color gradient for priority_score column (displayed as 0–100 integer)."""
            try:
                v = float(str(val))
            except ValueError:
                return ""
            if v >= 70:
                return "background-color:#bfdbfe; color:#1e3a5f; font-weight:700"
            if v >= 50:
                return "background-color:#dbeafe; color:#1e40af; font-weight:600"
            if v >= 35:
                return "background-color:#eff6ff; color:#1d4ed8"
            return ""

        display_df = restock_df.copy()
        # Preferred column order for readability
        def _impact_label_bg(val: str) -> str:
            """Color for the impact_label column in the restock table."""
            v = str(val)
            if v in ("Revenue at Risk", "Profit at Risk", "Money Lost"):
                return "background-color:#fee2e2; color:#7f1d1d; font-weight:600"
            if v == "Potential Revenue at Risk":
                return "background-color:#fff7ed; color:#7c2d12; font-weight:600"
            if v == "Revenue Opportunity":
                return "background-color:#dbeafe; color:#1e3a8a; font-weight:600"
            if v in ("Operational Risk", "Cash Locked", "Data Quality Issue"):
                return "background-color:#fef3c7; color:#78350f; font-weight:600"
            return ""

        def _impact_conf_bg(val: str) -> str:
            """Color for the impact_confidence column in the restock table."""
            return {
                "High":   "background-color:#ccfbf1; color:#0f766e; font-weight:700",
                "Medium": "background-color:#fef3c7; color:#b45309; font-weight:600",
                "Low":    "background-color:#f1f5f9; color:#475569",
            }.get(str(val), "")

        preferred_order = [
            "item_name", "category", "vendor",
            "priority_score", "action_window",
            "impact_label", "impact_value", "effective_impact", "impact_confidence", "impact_basis",
            "units_sold", "total_sales", "daily_velocity",
            "urgency", "urgency_level",
            "confidence_score", "confidence_level", "action_type",
            "recommended_action",
        ]
        present = [c for c in preferred_order if c in display_df.columns]
        extras = [c for c in display_df.columns if c not in present]
        display_df = display_df[present + extras]

        if "daily_velocity" in display_df.columns:
            display_df["daily_velocity"] = display_df["daily_velocity"].map("{:.1f}".format)
        if "confidence_score" in display_df.columns:
            display_df["confidence_score"] = display_df["confidence_score"].map("{:.0f}".format)
        if "total_sales" in display_df.columns:
            display_df["total_sales"] = display_df["total_sales"].map("${:,.2f}".format)
        if "impact_value" in display_df.columns:
            display_df["impact_value"] = display_df["impact_value"].map(
                lambda x: f"${float(x):,.0f}" if str(x) not in ("nan", "None", "") else "—"
            )
        if "effective_impact" in display_df.columns:
            display_df["effective_impact"] = display_df["effective_impact"].map(
                lambda x: f"${float(x):,.0f}" if str(x) not in ("nan", "None", "") else "—"
            )
        # Display priority_score as integer out of 100 for readability
        if "priority_score" in display_df.columns:
            display_df["priority_score"] = display_df["priority_score"].map(
                lambda x: int(round(float(x) * 100)) if str(x) not in ("nan", "") else "—"
            )

        styled = display_df.style
        if "priority_score" in display_df.columns:
            styled = styled.map(_priority_score_bg, subset=["priority_score"])
        if "action_window" in display_df.columns:
            styled = styled.map(_action_window_bg, subset=["action_window"])
        if "impact_label" in display_df.columns:
            styled = styled.map(_impact_label_bg, subset=["impact_label"])
        if "impact_confidence" in display_df.columns:
            styled = styled.map(_impact_conf_bg, subset=["impact_confidence"])
        if "urgency" in display_df.columns:
            styled = styled.map(_urgency_bg, subset=["urgency"])
        if "urgency_level" in display_df.columns:
            styled = styled.map(_urgency_level_bg, subset=["urgency_level"])
        if "confidence_level" in display_df.columns:
            styled = styled.map(_confidence_bg, subset=["confidence_level"])
        if "action_type" in display_df.columns:
            styled = styled.map(_action_type_bg, subset=["action_type"])

        st.dataframe(styled, use_container_width=True)
        st.caption(
            f"**Impact Label / Value** — "
            f"🔴 Revenue/Profit at Risk: est. loss if item stocks out ({days_horizon}-day window, profit-based when cost available); "
            "🔴 Money Lost: item sold below cost; "
            "🟠 Potential Revenue at Risk: fast-moving VERIFY item (uncertain); "
            "🔍 Data Quality Issue: slow VERIFY item, no estimate; "
            "⚙️ Operational Risk: Low confidence, count required.  \n"
            "**Priority Score** — composite score (0–100): urgency (35 %), revenue (30 %), "
            "action type (20 %), confidence (15 %). See 🎯 Priority Actions tab.  \n"
            "**Action Type** — "
            "🟢 REORDER: data reliable, proceed; "
            "🟡 VERIFY + POSSIBLE ACTION: verify stock first; "
            "🔴 VERIFY ONLY: physical count required.  \n"
            "**Urgency Level** — High (top-revenue + fast-selling) / Medium / Low.  \n"
            "**Confidence** — High: reliable data · Medium: verify first · Low: count required."
        )


# ---- Slow Movers tab ----------------------------------------------------
with tab_slow:
    slow_df: pd.DataFrame = metrics["slow_movers"]
    if slow_df.empty:
        st.info("No slow movers identified.")
    else:
        st.subheader(f"Slow Movers — Bottom 15% by Category ({len(slow_df)} items)")
        st.dataframe(
            slow_df.style.format({
                "units_sold": "{:,.0f}",
                "total_sales": "${:,.2f}",
            }, na_rep="—"),
            use_container_width=True,
        )
        st.caption(
            "These items sold below the 15th percentile within their category. "
            "Consider discounting, bundling, or discontinuing."
        )


# ---- Margin tab ---------------------------------------------------------
with tab_margin:
    margin_df: pd.DataFrame = metrics["margin_analysis"]
    if margin_df.empty:
        st.info("Margin data unavailable — upload a CSV with a cost column.")
    else:
        st.subheader("Gross Margin by Item")

        flag_counts = margin_df["margin_flag"].value_counts()
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Negative Margin", int(flag_counts.get("Negative", 0)), delta_color="inverse")
        mc2.metric("Low (<10%)", int(flag_counts.get("Low (<10%)", 0)), delta_color="inverse")
        mc3.metric("Watch (10-25%)", int(flag_counts.get("Watch", 0)))
        mc4.metric("Healthy (≥25%)", int(flag_counts.get("OK", 0)))

        def _margin_row_color(row: pd.Series) -> list[str]:
            flag = row.get("margin_flag", "")
            if flag == "Negative":
                return ["background-color:#fee2e2"] * len(row)
            if flag == "Low (<10%)":
                return ["background-color:#ffedd5"] * len(row)
            if flag == "Watch":
                return ["background-color:#fef9c3"] * len(row)
            return [""] * len(row)

        st.dataframe(
            margin_df.style
            .apply(_margin_row_color, axis=1)
            .format({
                "avg_margin_pct": "{:.1f}%",
                "total_sales": "${:,.2f}",
                "units_sold": "{:,.0f}",
            }, na_rep="—"),
            use_container_width=True,
        )


# ---- Category tab -------------------------------------------------------
with tab_category:
    cat_df2: pd.DataFrame = metrics["category_breakdown"]
    if cat_df2.empty:
        st.info("No category data available.")
    else:
        st.subheader("Category Performance Summary")
        st.dataframe(
            cat_df2.style.format({
                "total_sales": "${:,.2f}",
                "units_sold": "{:,.0f}",
                "avg_margin_pct": "{:.1f}%",
                "revenue_share_pct": "{:.1f}%",
            }, na_rep="—"),
            use_container_width=True,
        )

        import plotly.express as px
        fig = px.pie(
            cat_df2, values="total_sales", names="category",
            hole=0.35, title="Revenue Share by Category",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), height=380)
        st.plotly_chart(fig, use_container_width=True)


# ---- Inventory Confidence tab -------------------------------------------
with tab_confidence:
    conf_df: pd.DataFrame = metrics.get("inventory_confidence", pd.DataFrame())
    if conf_df.empty:
        st.info("No confidence data available.")
    else:
        summary = confidence_summary(conf_df)

        st.subheader("Inventory Data Confidence Overview")

        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Total Items Scored", summary["total"])
        cc2.metric(
            "High Confidence",
            f"{summary['high']} ({summary.get('high_pct', 0):.0f}%)",
            help="Score 70–100: data is reliable, restock recommendations are actionable.",
        )
        cc3.metric(
            "Medium Confidence",
            f"{summary['medium']} ({summary.get('medium_pct', 0):.0f}%)",
            help="Score 40–69: some anomalies detected — verify stock before ordering.",
        )
        cc4.metric(
            "Low Confidence",
            f"{summary['low']} ({summary.get('low_pct', 0):.0f}%)",
            delta_color="inverse",
            help="Score 0–39: multiple data quality issues — physical count recommended.",
        )

        st.markdown("---")

        # Color-code rows by confidence level
        def _conf_row_bg(row: pd.Series) -> list[str]:
            level = row.get("confidence_level", "")
            palette = {
                "High": "background-color:#dcfce7",
                "Medium": "background-color:#fef9c3",
                "Low": "background-color:#fee2e2",
            }
            return [palette.get(str(level), "")] * len(row)

        # Display columns (hide internal _* columns)
        display_cols = [c for c in conf_df.columns if not c.startswith("_")]
        st.subheader("Per-Item Confidence Scores")
        st.dataframe(
            conf_df[display_cols]
            .style
            .apply(_conf_row_bg, axis=1)
            .format({"confidence_score": "{:.0f}"}, na_rep="—"),
            use_container_width=True,
        )

        st.markdown("---")
        st.caption(
            "**How the score is calculated (starts at 100):**\n\n"
            "- **Negative Inventory** — the on-hand / current_stock column "
            "contained negative values in the raw data. This means the POS "
            "recorded more units leaving than were ever received — a data "
            "integrity problem. Requires investigation of receiving records. "
            "Penalty: **−40 pts**\n\n"
            "- **Returns / Corrections** — units_sold < 0 rows exist (refunds, "
            "voids, POS corrections). These are legitimate business events and "
            "are NOT the same as negative inventory. "
            "Penalty: **−10 pts** (light)\n\n"
            "- **Zero-Sales Rows** — item appears in the data with units_sold = 0 "
            "(tracked but nothing sold that day). May indicate data-entry issues. "
            "Penalty: **−30 pts**\n\n"
            "- **High Variance** — day-to-day coefficient of variation > 1.5 "
            "(extremely erratic): **−20 pts**; CV 0.8–1.5 (moderate): **−10 pts**\n\n"
            "- **Sales Spike** — a single day exceeded 3× the item's average "
            "daily sales. May indicate a bulk order or data entry error. "
            "Penalty: **−15 pts**\n\n"
            "- **Sparse Coverage** — item was present on fewer than 30% of the "
            "period's days. "
            "Penalty: **−15 pts**\n\n"
            "**Levels:** High (70–100) · Medium (40–69) · Low (0–39)"
        )

        # Bar chart of scores
        if len(conf_df) > 1:
            import plotly.express as px

            color_map = {"High": "#16a34a", "Medium": "#d97706", "Low": "#dc2626"}
            fig_conf = px.bar(
                conf_df[display_cols].sort_values("confidence_score"),
                x="confidence_score",
                y="item_name",
                orientation="h",
                color="confidence_level",
                color_discrete_map=color_map,
                labels={"confidence_score": "Confidence Score (0–100)", "item_name": "Item"},
                title="Inventory Confidence Scores by Item",
            )
            fig_conf.update_layout(
                margin=dict(l=0, r=0, t=40, b=0),
                height=max(300, len(conf_df) * 35),
                legend_title_text="Confidence Level",
            )
            st.plotly_chart(fig_conf, use_container_width=True)


# ---- AI Recommendations tab ---------------------------------------------
with tab_ai:
    if ai_result is None:
        st.info(
            "Click **🤖 Generate AI Recommendations** in the sidebar to get "
            "GPT-4o-powered insights. Requires an OpenAI API key."
        )
    elif ai_result.get("error"):
        st.error(f"AI analysis failed: {ai_result['error']}")
    else:
        sections = ai_result.get("sections", {})

        section_meta = [
            ("executive_summary", "📋 Executive Summary"),
            ("restock_recommendations", "🔔 Top 3 Restock Recommendations"),
            ("slow_mover_actions", "🐢 Slow Mover Actions"),
            ("margin_concerns", "💰 Margin Concerns"),
            ("inventory_confidence_notes", "🔎 Inventory Data Confidence"),
            ("strategic_recommendations", "🎯 Strategic Recommendations"),
        ]

        for key, title in section_meta:
            content = sections.get(key, "")
            if content:
                st.subheader(title)
                st.markdown(content)
                st.markdown("---")

        if not any(sections.get(k) for k, _ in section_meta):
            st.markdown(ai_result.get("raw_response", ""))


# ---- Raw Data tab -------------------------------------------------------
with tab_raw:
    st.subheader("Processed Data Preview")
    st.caption(f"{len(df):,} rows × {len(df.columns)} columns after cleaning")

    col_filter = st.multiselect(
        "Show columns",
        options=list(df.columns),
        default=list(df.columns),
        key="raw_col_filter",
    )
    display_df = df[col_filter] if col_filter else df

    st.dataframe(display_df.head(500), use_container_width=True)

    if len(df) > 500:
        st.caption("Showing first 500 rows.")

    st.subheader("Column Mapping Used")
    st.json(mapping)

# ---------------------------------------------------------------------------
# PDF Download — always visible in sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("---")
    st.subheader("Export")

    if st.button("📄 Generate PDF Report", use_container_width=True):
        with st.spinner("Building PDF…"):
            try:
                pdf_bytes = generate_pdf(metrics, ai_result=ai_result, store_name=store_name)
                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=f"sales_report_{kpis.get('date_from','')}_to_{kpis.get('date_to','')}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"PDF generation failed: {exc}")

    # CSV download of cleaned data
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=csv_data,
        file_name="cleaned_sales_data.csv",
        mime="text/csv",
        use_container_width=True,
    )
