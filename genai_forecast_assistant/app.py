"""
app.py – Sam's Club Store Forecast Intelligence Dashboard
Dataset: _Clone__KPI_outcome_ext_fst_lh.csv
Run:  streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Sam's Club | Forecast Intelligence",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sam's Club Theme ──────────────────────────────────────────────────────────
SAMS_BLUE      = "#0067A0"
SAMS_DARK      = "#003D6B"
SAMS_LIGHT     = "#E8F4FD"
SAMS_YELLOW    = "#FFC220"
SAMS_RED       = "#D0021B"
SAMS_GREEN     = "#2E7D32"
SAMS_ORANGE    = "#E65100"
SAMS_PURPLE    = "#6A1B9A"
SAMS_GREY      = "#546E7A"
SAMS_TEAL      = "#00838F"

COLOR_MAP = {
    "under":        SAMS_RED,
    "over":         SAMS_ORANGE,
    "insufficient": SAMS_PURPLE,
    "good":         SAMS_GREEN,
}

MODEL_COLOR_MAP = {
    "Prophet":  SAMS_BLUE,
    "XGBoost":  SAMS_TEAL,
    "Naive":    SAMS_GREY,
    "Original": SAMS_ORANGE,
    "N/A":      "#BDBDBD",
}

st.markdown(f"""
<style>
  [data-testid="stAppViewContainer"] {{ background:#f0f4f8; }}
  [data-testid="stSidebar"] {{ background:{SAMS_DARK} !important; }}
  [data-testid="stSidebar"] p,
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3,
  [data-testid="stSidebar"] h4,
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] .stMarkdown,
  [data-testid="stSidebar"] .stCaption,
  [data-testid="stSidebar"] small,
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{ color:white !important; }}
  [data-testid="stSidebar"] hr {{ border-color:rgba(255,255,255,.25); }}
  [data-testid="stSidebar"] [data-baseweb="tag"] {{ background:rgba(255,255,255,.18); }}
  [data-testid="stSidebar"] [data-baseweb="tag"] span {{ color:white !important; }}
  [data-testid="stSidebar"] [data-testid="stExpander"] summary span {{ color:white !important; }}
  [data-testid="stSidebar"] input,
  [data-testid="stSidebar"] [data-baseweb="select"] [data-testid="stMarkdownContainer"],
  [data-testid="stSidebar"] [role="listbox"] {{ color:{SAMS_DARK} !important; }}
  [data-testid="stSidebar"] .stButton > button {{
      background:{SAMS_YELLOW}; color:{SAMS_DARK}; font-weight:700;
      border:none; border-radius:6px; width:100%;
  }}
  .sams-header {{
      background:linear-gradient(135deg,{SAMS_DARK} 0%,{SAMS_BLUE} 100%);
      color:white; padding:18px 28px; border-radius:10px;
      margin-bottom:20px; display:flex; align-items:center; gap:14px;
  }}
  .sams-header h1 {{ margin:0; font-size:1.5rem; font-weight:800; color:white; }}
  .sams-header p  {{ margin:0; font-size:.85rem; opacity:.85; color:white; }}
  .sams-badge {{
      background:{SAMS_YELLOW}; color:{SAMS_DARK}; font-weight:800;
      padding:4px 12px; border-radius:20px; font-size:.8rem;
  }}
  .kpi-card {{
      background:white; border:none; border-top:4px solid {SAMS_BLUE};
      border-radius:10px; padding:18px 14px; text-align:center;
      box-shadow:0 2px 8px rgba(0,103,160,.10);
  }}
  .kpi-val  {{ font-size:1.9rem; font-weight:800; color:{SAMS_DARK}; }}
  .kpi-lbl  {{ font-size:.78rem; color:{SAMS_GREY}; margin-top:5px; text-transform:uppercase; letter-spacing:.04em; }}
  .kpi-card.alert {{ border-top-color:{SAMS_RED}; }}
  .kpi-card.warn  {{ border-top-color:{SAMS_ORANGE}; }}
  .kpi-card.good  {{ border-top-color:{SAMS_GREEN}; }}
  .kpi-card.teal  {{ border-top-color:{SAMS_TEAL}; }}
  .section-hdr {{
      font-size:1rem; font-weight:700; color:{SAMS_DARK};
      border-left:4px solid {SAMS_BLUE}; padding-left:10px;
      margin:22px 0 10px 0;
  }}
  .fcst-card {{
      background:linear-gradient(135deg,{SAMS_BLUE} 0%,{SAMS_DARK} 100%);
      color:white; border-radius:10px; padding:20px 24px;
  }}
  .fcst-card h3 {{ color:white; margin:0 0 4px 0; font-size:1rem; opacity:.8; }}
  .fcst-card .fcst-big {{ font-size:3rem; font-weight:900; color:{SAMS_YELLOW}; line-height:1.1; }}
  .fcst-card .fcst-item {{ font-size:.85rem; opacity:.9; margin-top:8px; }}
  .source-box {{
      background:{SAMS_LIGHT}; border-left:4px solid {SAMS_BLUE};
      padding:8px 12px; border-radius:4px; font-size:.82rem;
      margin-top:6px; color:{SAMS_DARK};
  }}
  .expl-box {{
      background:#F3E5F5; border-left:4px solid {SAMS_PURPLE};
      padding:8px 12px; border-radius:4px; font-size:.82rem;
      margin-top:6px; color:#311B92;
  }}
  [data-testid="stTabs"] button[role="tab"] {{
      background:{SAMS_LIGHT}; color:{SAMS_DARK};
      border:1px solid rgba(0,0,0,0.08); border-bottom:none;
      border-radius:10px 10px 0 0; padding:10px 18px; margin-right:4px;
  }}
  [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
      background:{SAMS_YELLOW}; color:{SAMS_DARK}; font-weight:700;
      border-color:{SAMS_YELLOW};
  }}
  [data-testid="stTabs"] button[role="tab"]:hover {{ background:rgba(255,194,32,0.16); }}
  .sev-Critical {{ color:{SAMS_RED}; font-weight:700; }}
  .sev-High     {{ color:{SAMS_ORANGE}; font-weight:600; }}
  .sev-Medium   {{ color:#F57F17; }}
  .sev-Low      {{ color:{SAMS_GREEN}; }}
  [data-baseweb="select"] {{ background:#000 !important; }}
  [data-baseweb="select"] input {{ background:#000 !important; color:#fff !important; }}
  [data-baseweb="select"] [role="listbox"] {{ background:#000 !important; color:#fff !important; }}
  [data-testid="stSelectbox"] label {{ color:#000 !important; }}
  [data-testid="stMetric"] label {{ color:#000 !important; }}
  [data-testid="stMetric"] [data-testid="stMetricValue"] {{ color:#000 !important; }}
  h3 {{ color:{SAMS_DARK} !important; }}
  [data-testid="stCaption"] {{ color:{SAMS_DARK} !important; }}
  [data-testid="stCaption"] * {{ color:{SAMS_DARK} !important; }}
  [data-testid="stMarkdown"] strong {{ color:{SAMS_DARK} !important; }}
  [data-testid="stMarkdown"] b {{ color:{SAMS_DARK} !important; }}
</style>""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sams-header">
  <span style="font-size:2.4rem">🏪</span>
  <div>
    <h1>Sam's Club Store Forecast Intelligence</h1>
    <p>AI-powered demand anomaly detection &amp; ordering recommendations for club managers</p>
  </div>
  <span class="sams-badge">STORE MANAGER DASHBOARD</span>
</div>""", unsafe_allow_html=True)

# ── Data & Pipeline ────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "data" / "_Clone__KPI_outcome_ext_fst_lh.csv"

@st.cache_resource(show_spinner="Building AI knowledge base...")
def init_pipeline():
    from src.phase6.integration_pipeline import ForecastAssistant
    return ForecastAssistant.build(data_path=DATA_PATH)

@st.cache_data(show_spinner="Loading store data...")
def load_df():
    from src.phase4.data_ingestion import load_data
    return load_data(DATA_PATH)

df_raw = load_df()
from src.phase4.model_metrics import (
    compute_classification_matrix,
    compute_dataset_coverage,
    compute_model_metrics,
    compute_selection_summary,
)
model_metrics_df = compute_model_metrics(df_raw)
selection_summary_df = compute_selection_summary(df_raw)
classification_matrix_df = compute_classification_matrix(df_raw)
coverage_summary = compute_dataset_coverage(df_raw)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Sam's Club")
    st.markdown("### Forecast Intelligence")
    st.divider()

    try:
        from src.phase3.llm_config import check_ollama_connection, get_best_model
        ollama_ok  = check_ollama_connection()
        model_name = get_best_model() or "—"
    except Exception:
        ollama_ok, model_name = False, "—"

    if ollama_ok:
        st.markdown(f"**AI Status:** 🟢 Online ({model_name})")
    else:
        st.markdown("**AI Status:** 🟡 Rule-based mode")
        with st.expander("Enable AI Assistant"):
            st.code("ollama pull llama3.2\nollama serve", language="bash")

    st.divider()
    st.markdown("**<span style='color:white'>Filter by Item</span>**", unsafe_allow_html=True)
    items_all = sorted(df_raw["item_desc"].unique().tolist())
    sel_items = st.multiselect("Items", items_all,
                               default=items_all[:5] if len(items_all) > 5 else items_all)

    st.markdown("**<span style='color:white'>Filter by Forecast Status</span>**", unsafe_allow_html=True)
    classes_all = ["under", "over", "insufficient", "good"]
    sel_classes = st.multiselect("Status", classes_all,
                                 default=["under", "over", "insufficient"])

    st.markdown("**<span style='color:white'>Filter by Model</span>**", unsafe_allow_html=True)
    models_all = sorted(df_raw["selected_model"].dropna().unique().tolist())
    default_models = [m for m in models_all if m != "Unscored"] or models_all
    sel_models = st.multiselect("Model", models_all, default=default_models)

    st.markdown("**<span style='color:white'>Date Range</span>**", unsafe_allow_html=True)
    min_d = df_raw["wanted_date"].min().date()
    max_d = df_raw["wanted_date"].max().date()
    date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d, label_visibility="collapsed")

    st.divider()
    if st.button("Rebuild AI Knowledge Base"):
        st.cache_resource.clear()
        from src.phase4.vector_store import rebuild_store
        rebuild_store(df_raw)
        st.success("Rebuilt!")

# ── Apply filters ──────────────────────────────────────────────────────────────
df = df_raw.copy()
if sel_items:
    df = df[df["item_desc"].isin(sel_items)]
if sel_classes:
    df = df[df["consensus_class"].isin(sel_classes)]
if sel_models:
    df = df[df["selected_model"].isin(sel_models)]
if len(date_range) == 2:
    df = df[(df["wanted_date"] >= pd.Timestamp(date_range[0])) &
            (df["wanted_date"] <= pd.Timestamp(date_range[1]))]

# ── Pipeline ───────────────────────────────────────────────────────────────────
if "assistant" not in st.session_state:
    try:
        st.session_state.assistant = init_pipeline()
    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.stop()
assistant = st.session_state.assistant

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "   📊 Dashboard   ",
    "   🤖 AI Order Advisor   ",
    "   🔍 Alert Explorer   ",
    "   📈 Model Insights   ",
    "   ⚙️ System Health   ",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 – DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:

    # ── KPI Row ────────────────────────────────────────────────────────────────
    total       = len(df_raw)
    scored      = int(coverage_summary["scored_rows"])
    n_oor       = int((df_raw["within_bounds"] == 0).sum())
    n_under     = int((df_raw["consensus_class"] == "under").sum())
    n_over      = int((df_raw["consensus_class"] == "over").sum())
    n_insuf     = int((df_raw["consensus_class"] == "insufficient").sum())
    sales_gap   = float(df_raw["original_fcst_sales_lost"].sum())
    pct_oor     = n_oor / max(total, 1) * 100
    avg_spu     = float(df_raw["sales_per_unit"].mean()) if "sales_per_unit" in df_raw.columns else 0
    n_closed    = int(df_raw["ClubsClosed"].sum()) if "ClubsClosed" in df_raw.columns else 0

    c1,c2,c3,c4,c5,c6,c7,c8 = st.columns(8)
    cards = [
        (c1, str(total),               "Total SKU-Days Tracked",   ""),
        (c2, str(scored),              "Scored Model Rows",        "teal"),
        (c3, f"{pct_oor:.1f}%",        "Out-of-Bounds Rate",       "alert"),
        (c4, str(n_under),             "Under-Ordered Events",     "alert"),
        (c5, str(n_over),              "Over-Ordered Events",      "warn"),
        (c6, str(n_insuf),             "Needs Review",             "warn"),
        (c7, f"${abs(sales_gap):,.0f}","Cumulative Sales Gap",     "good"),
        (c8, f"${avg_spu:.2f}",        "Avg Sales / Unit",         "teal"),
    ]
    for col, val, lbl, cls in cards:
        col.markdown(
            f'<div class="kpi-card {cls}"><div class="kpi-val">{val}</div>'
            f'<div class="kpi-lbl">{lbl}</div></div>',
            unsafe_allow_html=True)

    st.markdown("")

    # ── Sales Trend ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">Sales Trend & Forecast Anomalies</div>',
                unsafe_allow_html=True)

    item_for_trend = st.selectbox(
        "Select item to analyse:",
        options=sorted(df_raw["item_desc"].unique().tolist()),
        index=0, key="trend_item"
    )
    df_item = df_raw[df_raw["item_desc"] == item_for_trend].sort_values("wanted_date")

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=df_item["wanted_date"], y=df_item["sum_scan_cnt"],
        name="Actual Units Sold", mode="lines",
        line=dict(color=SAMS_BLUE, width=2.5),
    ))
    fig_trend.add_trace(go.Scatter(
        x=pd.concat([df_item["wanted_date"], df_item["wanted_date"][::-1]]),
        y=pd.concat([df_item["upper_bound"], df_item["lower_bound"][::-1]]),
        fill="toself", fillcolor="rgba(0,103,160,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Forecast Confidence Band", showlegend=True,
    ))
    # EWMA overlay (new feature)
    if "ewma_sum_scan_cnt" in df_item.columns:
        fig_trend.add_trace(go.Scatter(
            x=df_item["wanted_date"], y=df_item["ewma_sum_scan_cnt"],
            name="EWMA Trend", mode="lines",
            line=dict(color=SAMS_TEAL, width=1.5, dash="dot"),
            opacity=0.8,
        ))
    for cls, colour in COLOR_MAP.items():
        sub = df_item[df_item["consensus_class"] == cls]
        if sub.empty:
            continue
        fig_trend.add_trace(go.Scatter(
            x=sub["wanted_date"], y=sub["sum_scan_cnt"],
            mode="markers", name=cls.capitalize(),
            marker=dict(color=colour, size=9, symbol="circle",
                        line=dict(color="white", width=1.5)),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Actual: %{y} units<br>"
                "Forecast: %{customdata[1]:.0f}<br>"
                "Variance: %{customdata[2]:+.1f}%<br>"
                "Sales Impact: $%{customdata[3]:,.2f}<br>"
                "Model: %{customdata[4]}<extra></extra>"
            ),
            customdata=sub[["date_str","display_forecast","variance_pct",
                             "original_fcst_sales_lost","selected_model"]].values,
        ))
    # Mark club-closed days
    closed_days = df_item[df_item["ClubsClosed"] == 1]
    if not closed_days.empty:
        fig_trend.add_trace(go.Scatter(
            x=closed_days["wanted_date"], y=closed_days["sum_scan_cnt"],
            mode="markers", name="Club Closed",
            marker=dict(color="#000000", size=10, symbol="x"),
        ))
    fig_trend.update_layout(
        height=380, margin=dict(t=10, b=10, l=0, r=0),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", y=1.08),
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor="#e8ecf0", title="Units"),
        font=dict(family="Arial, sans-serif"),
    )
    st.plotly_chart(fig_trend, width="stretch")

    # ── Forecast Correction + Order Status Mx ─────────────────────────────────
    col_corr, col_pie = st.columns([3, 1])

    with col_corr:
        st.markdown('<div class="section-hdr">Forecast Correction: Original vs AI-Adjusted</div>',
                    unsafe_allow_html=True)
        fig_corr = go.Figure()
        fig_corr.add_trace(go.Scatter(
            x=df_item["wanted_date"], y=df_item["fcst_unstandardized"],
            name="Original Forecast", mode="lines",
            line=dict(color="#B0BEC5", width=2, dash="dot"),
        ))
        fig_corr.add_trace(go.Scatter(
            x=df_item["wanted_date"], y=df_item["display_forecast"],
            name="Selected Forecast", mode="lines",
            line=dict(color=SAMS_YELLOW, width=2.5),
        ))
        fig_corr.add_trace(go.Scatter(
            x=df_item["wanted_date"], y=df_item["sum_scan_cnt"],
            name="Actual Sold", mode="lines",
            line=dict(color=SAMS_BLUE, width=1.5, dash="dash"),
            opacity=0.7,
        ))
        # Prophet & XGBoost forecasts (new)
        if "prophet_fcst" in df_item.columns:
            fig_corr.add_trace(go.Scatter(
                x=df_item["wanted_date"], y=df_item["prophet_fcst"],
                name="Prophet Forecast", mode="lines",
                line=dict(color=SAMS_TEAL, width=1.2, dash="dot"),
                opacity=0.6,
            ))
        if "xgboost_fcst" in df_item.columns:
            fig_corr.add_trace(go.Scatter(
                x=df_item["wanted_date"], y=df_item["xgboost_fcst"],
                name="XGBoost Forecast", mode="lines",
                line=dict(color=SAMS_PURPLE, width=1.2, dash="dot"),
                opacity=0.6,
            ))
        changed = df_item[(df_item["is_scored_row"]) & (df_item["new_forecast"] != df_item["fcst_unstandardized"])]
        if not changed.empty:
            fig_corr.add_trace(go.Scatter(
                x=changed["wanted_date"], y=changed["new_forecast"],
                mode="markers", name="Correction Applied",
                marker=dict(color=SAMS_YELLOW, size=8, symbol="diamond",
                            line=dict(color=SAMS_DARK, width=1)),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Original: %{customdata[1]:.0f}<br>"
                    "Corrected: %{y:.0f}<br>"
                    "Model: %{customdata[2]}<extra></extra>"
                ),
                customdata=changed[["date_str","fcst_unstandardized","selected_model"]].values,
            ))
        fig_corr.update_layout(
            height=320, margin=dict(t=10, b=10, l=0, r=0),
            paper_bgcolor="white", plot_bgcolor="white",
            legend=dict(orientation="h", y=1.1),
            xaxis=dict(showgrid=False, title=""),
            yaxis=dict(showgrid=True, gridcolor="#e8ecf0", title="Units"),
            font=dict(family="Arial, sans-serif"),
        )
        st.plotly_chart(fig_corr, width="stretch")

        n_changed    = len(changed)
        n_total_item = len(df_item)
        avg_orig     = df_item["fcst_unstandardized"].mean()
        avg_new      = df_item["display_forecast"].mean()
        pct_chg      = (avg_new - avg_orig) / max(avg_orig, 1) * 100
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Days Forecast Was Corrected",   f"{n_changed} / {n_total_item}")
        sc2.metric("Avg Original Forecast (units)", f"{avg_orig:.1f}")
        sc3.metric("Avg AI-Adjusted Forecast",      f"{avg_new:.1f}",
                   delta=f"{pct_chg:+.1f}% vs original")
        if "sales_per_unit" in df_item.columns:
            sc4.metric("Avg Sales / Unit", f"${df_item['sales_per_unit'].mean():.2f}")

    with col_pie:
        st.markdown('<div class="section-hdr">Order Status Mix</div>', unsafe_allow_html=True)
        cc = df_raw["consensus_class"].value_counts().reset_index()
        cc.columns = ["class", "count"]
        fig_pie = px.pie(cc, values="count", names="class",
                         color="class", color_discrete_map=COLOR_MAP, height=220)
        fig_pie.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        fig_pie.update_layout(showlegend=False, margin=dict(t=0,b=0,l=0,r=0))
        st.plotly_chart(fig_pie, width="stretch")

        st.markdown('<div class="section-hdr">Model Selected</div>', unsafe_allow_html=True)
        mc = selection_summary_df.rename(columns={"selected_rows": "count"}).copy()
        mc = mc[["model", "count"]] if not mc.empty else pd.DataFrame(columns=["model", "count"])
        mc["color"] = mc["model"].map(lambda m: MODEL_COLOR_MAP.get(m, SAMS_GREY))
        fig_model = px.bar(mc, x="count", y="model", orientation="h",
                           color="model",
                           color_discrete_map=MODEL_COLOR_MAP,
                           height=160)
        fig_model.update_layout(margin=dict(t=0,b=0,l=0,r=0), showlegend=False,
                                 xaxis_title="", yaxis_title="",
                                 paper_bgcolor="white", plot_bgcolor="white")
        st.plotly_chart(fig_model, width="stretch")

    # ── Latest Forecast Card + Alert Table ─────────────────────────────────────
    col_latest, col_alerts = st.columns([1, 3])

    with col_latest:
        st.markdown('<div class="section-hdr">Latest Day Forecast</div>', unsafe_allow_html=True)
        latest_row     = df_item.sort_values("wanted_date").iloc[-1]
        latest_date    = latest_row["date_str"]
        latest_fcst    = int(latest_row["display_forecast"])
        latest_orig    = int(latest_row["fcst_unstandardized"])
        latest_actual  = int(latest_row["sum_scan_cnt"])
        latest_model   = latest_row["selected_model"]
        latest_cls     = latest_row["consensus_class"]
        latest_holiday = bool(latest_row["is_holiday"])
        latest_closed  = bool(latest_row.get("ClubsClosed", 0))
        holiday_note   = "  🎉 HOLIDAY" if latest_holiday else ("  🚫 CLOSED" if latest_closed else "")
        chg_note       = f"(was {latest_orig})" if latest_fcst != latest_orig else "(unchanged)"
        st.markdown(f"""
<div class="fcst-card">
  <h3>RECOMMENDED ORDER QTY{holiday_note}</h3>
  <div class="fcst-big">{latest_fcst}</div>
  <div class="fcst-item">units &mdash; {item_for_trend[:30]}</div>
  <div class="fcst-item">Date: {latest_date} | Model: {latest_model}</div>
  <div class="fcst-item">{chg_note}</div>
  <div style="margin-top:10px;background:rgba(255,255,255,.15);
              border-radius:6px;padding:6px 10px;font-size:.8rem;">
    Status: <b>{latest_cls.upper()}</b> &nbsp;|&nbsp; Actual sold: {latest_actual} units
  </div>
</div>""", unsafe_allow_html=True)

    with col_alerts:
        st.markdown('<div class="section-hdr">Active Order Alerts (Out-of-Bounds)</div>',
                    unsafe_allow_html=True)
        oor = df_raw[df_raw["within_bounds"] == 0].copy()
        if oor.empty:
            st.info("No out-of-bounds records found.")
        else:
            oor_disp = oor[[
                "date_str","item_desc","store_nbr","sum_scan_cnt","display_forecast",
                "fcst_unstandardized","variance_units","variance_pct",
                "consensus_class","severity","original_fcst_sales_lost",
                "is_holiday","ClubsClosed","selected_model","prophet_class","xgboost_class"
            ]].copy()
            oor_disp.columns = [
                "Date","Item","Store","Actual Sold","Selected Forecast",
                "Orig Forecast","Variance","Var%",
                "Status","Severity","Sales Gap ($)","Holiday","Closed","Model","Prophet","XGBoost"
            ]
            oor_disp = oor_disp.sort_values("Sales Gap ($)")
            sev_bg = {
                "Critical": "background-color:#FFEBEE",
                "High":     "background-color:#FFF3E0",
                "Medium":   "background-color:#FFFDE7",
                "Low":      "background-color:#E8F5E9",
            }
            def highlight_row(row):
                bg = sev_bg.get(row["Severity"], "")
                return [bg] * len(row)
            st.dataframe(
                oor_disp.style
                    .apply(highlight_row, axis=1)
                    .format({"Var%": "{:+.1f}%", "Sales Gap ($)": "${:,.2f}"}),
                width="stretch", height=320,
            )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 – AI ORDER ADVISOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### AI Order Advisor")
    st.caption("Ask about any item, trend, or ordering decision. Powered by local AI with your store's data.")

    if not ollama_ok:
        st.info("AI is in rule-based mode. Install Ollama for richer responses.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    QUICK = [
        "Which items need an urgent order increase?",
        "What caused the recent forecast spike?",
        "Show me the worst forecast misses this week",
        "Which items are consistently over-ordered?",
        "What action should I take for under-forecasted items?",
        "Which items were affected by club closures?",
    ]
    st.markdown("**Quick Questions:**")
    qcols = st.columns(len(QUICK))
    for i, q in enumerate(QUICK):
        lbl = q[:32] + "..." if len(q) > 32 else q
        if qcols[i].button(lbl, key=f"q{i}", width="stretch"):
            st.session_state.messages.append({"role":"user","content":q})
            with st.spinner("Analysing store data..."):
                result = assistant.chat(q)
            st.session_state.messages.append({
                "role":"assistant","content":result["answer"],
                "sources":result.get("sources",[]),
                "elapsed":result.get("elapsed_sec",0),
                "llm":result.get("llm_used",False),
            })
            st.rerun()

    st.divider()
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant":
                srcs  = msg.get("sources", [])
                _lbl  = "[AI]" if msg.get("llm") else "[Rule-based]"
                with st.expander(f"Sources: {len(srcs)} records | {msg.get('elapsed',0):.2f}s | {_lbl}"):
                    for s in srcs[:3]:
                        st.markdown(
                            f'<div class="source-box">{s["content"][:220]}...</div>',
                            unsafe_allow_html=True)

    if prompt := st.chat_input("Ask about ordering, anomalies, or item performance..."):
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Checking store data..."):
                result = assistant.chat(prompt)
            st.write(result["answer"])
            st.session_state.messages.append({
                "role":"assistant","content":result["answer"],
                "sources":result.get("sources",[]),
                "elapsed":result.get("elapsed_sec",0),
                "llm":result.get("llm_used",False),
            })
            _lbl2 = "[AI]" if result.get("llm_used") else "[Rule-based]"
            with st.expander(f"Sources | {result['elapsed_sec']:.2f}s | {_lbl2}"):
                for s in result.get("sources",[])[:3]:
                    st.markdown(
                        f'<div class="source-box">{s["content"][:220]}...</div>',
                        unsafe_allow_html=True)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        assistant.pipeline.clear_history()
        st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 – ALERT EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Alert Explorer")
    st.caption("Review individual anomalies, explain root causes, and get ordering recommendations.")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        sev_filter = st.selectbox("Show severity:", ["All","Critical","High","Medium","Low"])
    with col_f2:
        cls_filter = st.selectbox("Show class:", ["All","under","over","insufficient","good"])

    sev_order = ["Critical","High","Medium","Low"]
    exp_df    = df_raw[df_raw["within_bounds"] == 0].copy()

    if sev_filter != "All":
        exp_df = exp_df[exp_df["severity"].isin(sev_order[:sev_order.index(sev_filter)+1])]
    if cls_filter != "All":
        exp_df = exp_df[exp_df["consensus_class"] == cls_filter]

    exp_df = exp_df.sort_values("wanted_date", ascending=False).reset_index(drop=True)

    if exp_df.empty:
        st.info("No alerts match this filter.")
    else:
        st.caption(f"Showing {min(30, len(exp_df))} of {len(exp_df)} alerts")
        for idx, row in exp_df.head(30).iterrows():
            sev  = row.get("severity","Low")
            cls  = row.get("consensus_class","good")
            sign = "over-ordered" if cls == "over" else ("under-ordered" if cls == "under" else cls)
            arrow = "▲" if row["variance_units"] > 0 else "▼"
            closed_flag = " 🚫" if row.get("ClubsClosed", 0) else ""
            holiday_flag = " 🎉" if row.get("is_holiday", 0) else ""
            lbl = (f"{row['date_str']}  |  {row['item_desc']}  |  "
                   f"Store {row['store_nbr']}  |  "
                   f"{sign.upper()} {arrow}{abs(row['variance_pct']):.0f}%  |  "
                   f"{sev}{holiday_flag}{closed_flag}")
            with st.expander(lbl):
                mc1,mc2,mc3 = st.columns(3)
                mc1.metric("Actual Units Sold",    int(row["sum_scan_cnt"]))
                mc2.metric("Selected Forecast", int(row["display_forecast"]))
                mc3.metric("Original Forecast",    int(row["fcst_unstandardized"]),
                           delta=f"{int(row['display_forecast'])-int(row['fcst_unstandardized']):+d} correction")

                mc4,mc5,mc6,mc7 = st.columns(4)
                mc4.metric("Sales Gap",        f"${row['original_fcst_sales_lost']:,.2f}")
                mc5.metric("Model Used",       row["selected_model"])
                mc6.metric("Sales / Unit",     f"${row.get('sales_per_unit',0):.2f}")
                mc7.metric("Holiday / Closed", f"{'🎉' if row.get('is_holiday',0) else '—'} / {'🚫' if row.get('ClubsClosed',0) else '—'}")

                # Model agreement panel
                st.caption(
                    f"Prophet: **{row['prophet_class']}** ({row.get('prophet_fcst',0):.0f} units)  |  "
                    f"XGBoost: **{row['xgboost_class']}** ({row.get('xgboost_fcst',0):.0f} units)  |  "
                    f"Naive: **{row.get('naive_class','N/A')}** ({row.get('naive_fcst',0):.0f} units)  |  "
                    f"Original model: **{row['unstd_class']}**"
                )

                # AI explanation snippet
                expl_summary = str(row.get("explanations_summary_ai_safe",""))
                if expl_summary and expl_summary != "nan":
                    with st.expander("📋 AI Explanation (pre-computed)"):
                        st.markdown(
                            f'<div class="expl-box">{expl_summary[:600]}</div>',
                            unsafe_allow_html=True)

                alert_d = {
                    "date":row["date_str"], "item":row["item_desc"],
                    "store":row["store_nbr"],
                    "actual_units":int(row["sum_scan_cnt"]),
                    "forecast_units":int(row["display_forecast"]),
                    "variance":int(row["variance_units"]),
                    "variance_pct":float(row["variance_pct"]),
                    "classification":cls,
                    "sales_impact":float(row["original_fcst_sales_lost"]),
                    "severity":sev,
                    "is_holiday":bool(row["is_holiday"]),
                    "selected_model":row["selected_model"],
                    "within_bounds":bool(row["within_bounds"]),
                    "prophet_class":row["prophet_class"],
                    "xgboost_class":row["xgboost_class"],
                }
                b1,b2 = st.columns(2)
                if b1.button("🔍 Explain Root Cause", key=f"exp_{idx}"):
                    with st.spinner("Analysing..."):
                        expl = assistant.explain(alert_d)
                    st.info(expl)
                if b2.button("📦 Get Order Recommendation", key=f"rec_{idx}"):
                    with st.spinner("Generating recommendation..."):
                        rec = assistant.recommend(alert_d)
                    st.success(rec)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 – MODEL INSIGHTS (NEW TAB)
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Model Insights")
    st.caption(
        "The file has 388 SKU-day observations; 121 rows contain selected-model outputs. "
        "Coverage is shown explicitly so unscored rows are not treated as model decisions."
    )

    st.markdown('<div class="section-hdr">Dataset Coverage</div>', unsafe_allow_html=True)
    cov1, cov2, cov3, cov4 = st.columns(4)
    cov1.metric("Total Rows", coverage_summary["total_rows"])
    cov2.metric("Scored Rows", coverage_summary["scored_rows"], delta=f"{coverage_summary['scored_pct']}%")
    cov3.metric("Unscored Rows", coverage_summary["unscored_rows"])
    cov4.metric("Source Columns", coverage_summary["columns"])

    st.markdown('<div class="section-hdr">Model Accuracy and Coverage</div>', unsafe_allow_html=True)
    if model_metrics_df.empty:
        st.info("No model metrics are available.")
    else:
        display_metrics = model_metrics_df.copy()
        display_metrics.columns = [
            "Model", "Coverage Rows", "Coverage %", "MAE Units", "RMSE Units",
            "Avg Sales Impact ($)", "Total Abs Sales Impact ($)", "Within Bounds %",
        ]
        st.dataframe(
            display_metrics.style.format({
                "Coverage %": "{:.1f}%",
                "MAE Units": "{:.2f}",
                "RMSE Units": "{:.2f}",
                "Avg Sales Impact ($)": "${:,.2f}",
                "Total Abs Sales Impact ($)": "${:,.2f}",
                "Within Bounds %": "{:.1f}%",
            }),
            width="stretch",
            height=210,
        )

        col_acc, col_sales = st.columns(2)
        with col_acc:
            metric_long = model_metrics_df.melt(
                id_vars="model",
                value_vars=["mae_units", "rmse_units"],
                var_name="metric",
                value_name="units",
            )
            metric_long["metric"] = metric_long["metric"].map({"mae_units": "MAE", "rmse_units": "RMSE"})
            fig_error = px.bar(
                metric_long,
                x="model",
                y="units",
                color="metric",
                barmode="group",
                height=280,
                labels={"model": "Model", "units": "Units", "metric": "Error"},
                color_discrete_map={"MAE": SAMS_BLUE, "RMSE": SAMS_TEAL},
            )
            fig_error.update_layout(margin=dict(t=10,b=10,l=0,r=0),
                                    paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig_error, width="stretch")
        with col_sales:
            fig_sales = px.bar(
                model_metrics_df,
                x="model",
                y="total_abs_sales_impact",
                color="model",
                color_discrete_map=MODEL_COLOR_MAP,
                height=280,
                labels={"model": "Model", "total_abs_sales_impact": "Total absolute sales impact ($)"},
            )
            fig_sales.update_layout(showlegend=False, margin=dict(t=10,b=10,l=0,r=0),
                                    paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig_sales, width="stretch")

    st.markdown('<div class="section-hdr">Classification Counts by Model</div>', unsafe_allow_html=True)
    if not classification_matrix_df.empty:
        class_plot = classification_matrix_df[
            classification_matrix_df["classification"].isin(["good", "under", "over", "insufficient"])
        ]
        fig_agree = px.bar(
            class_plot,
            x="model",
            y="count",
            color="classification",
            color_discrete_map=COLOR_MAP,
            barmode="stack",
            height=300,
            labels={"model": "Model", "count": "Rows", "classification": "Classification"},
        )
        fig_agree.update_layout(margin=dict(t=10,b=10,l=0,r=0),
                                paper_bgcolor="white", plot_bgcolor="white",
                                legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig_agree, width="stretch")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown('<div class="section-hdr">Selected Model Frequency</div>', unsafe_allow_html=True)
        if not selection_summary_df.empty:
            fig_sm = px.pie(
                selection_summary_df,
                values="selected_rows",
                names="model",
                color="model",
                color_discrete_map=MODEL_COLOR_MAP,
                height=280,
            )
            fig_sm.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
            fig_sm.update_layout(showlegend=False, margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig_sm, width="stretch")
    with col_m2:
        st.markdown('<div class="section-hdr">Target vs Predicted Accuracy</div>', unsafe_allow_html=True)
        scored_acc = df_raw[df_raw["is_scored_row"]][["target","predicted"]].dropna()
        if not scored_acc.empty:
            correct = int((scored_acc["target"] == scored_acc["predicted"]).sum())
            total_acc = len(scored_acc)
            accuracy = correct / max(total_acc, 1) * 100
            ac1, ac2 = st.columns(2)
            ac1.metric("Overall Accuracy", f"{accuracy:.1f}%")
            ac2.metric("Predictions", total_acc)
            conf = scored_acc.groupby(["target","predicted"]).size().reset_index(name="count")
            conf["target"] = conf["target"].map({0:"No anomaly",1:"Anomaly"})
            conf["predicted"] = conf["predicted"].map({0:"No anomaly",1:"Anomaly"})
            fig_conf = px.bar(
                conf,
                x="target",
                y="count",
                color="predicted",
                barmode="group",
                color_discrete_map={"No anomaly": SAMS_GREEN, "Anomaly": SAMS_RED},
                labels={"target": "Actual", "count": "Rows", "predicted": "Predicted"},
                height=210,
            )
            fig_conf.update_layout(margin=dict(t=10,b=10,l=0,r=0),
                                   paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig_conf, width="stretch")

    # ── Rolling Anomaly Count ──────────────────────────────────────────────────
    st.markdown('<div class="section-hdr">Rolling Anomaly Count (Past 30 Days)</div>',
                unsafe_allow_html=True)
    if "count_anomalies_past_30_days" in df_raw.columns:
        rolling_df = (df_raw.groupby("wanted_date")["count_anomalies_past_30_days"]
                      .mean().reset_index())
        fig_roll = go.Figure(go.Scatter(
            x=rolling_df["wanted_date"], y=rolling_df["count_anomalies_past_30_days"],
            fill="tozeroy", fillcolor="rgba(0,103,160,0.08)",
            line=dict(color=SAMS_BLUE, width=2),
            name="Avg Anomaly Count (30d)",
        ))
        fig_roll.update_layout(height=220, margin=dict(t=10,b=10,l=0,r=0),
                                paper_bgcolor="white", plot_bgcolor="white",
                                xaxis=dict(showgrid=False, title=""),
                                yaxis=dict(showgrid=True, gridcolor="#e8ecf0", title="Avg Count"),
                                font=dict(family="Arial, sans-serif"))
        st.plotly_chart(fig_roll, width="stretch")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 – SYSTEM HEALTH
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### System Health")

    if st.button("Run Health Checks"):
        with st.spinner("Running..."):
            checks = assistant.run_health_checks()
        for c in checks:
            icon = "✅" if c["status"]=="PASS" else ("⚠️" if c["status"]=="WARN" else "❌")
            st.markdown(f"{icon} **{c['check']}** — {c['detail']}")

    st.divider()
    status = assistant.system_status()
    perf   = status["performance"]

    pc1,pc2,pc3,pc4 = st.columns(4)
    pc1.metric("Total Queries",  perf["total_queries"])
    pc2.metric("Avg Latency",    f"{perf['avg_latency_sec']}s")
    pc3.metric("P95 Latency",    f"{perf['p95_latency_sec']}s")
    pc4.metric("Error Rate",     f"{perf['error_rate_pct']}%")

    st.divider()
    st.markdown("#### Data Coverage")
    ds = status["data_summary"]
    dc1,dc2,dc3,dc4 = st.columns(4)
    dc1.metric("Total Records",   ds["total_rows"])
    dc2.metric("Unique Items",    len(ds["items"]))
    dc3.metric("Anomaly Records", ds["anomaly_rows"])
    dc4.metric("Anomaly Rate",    f"{ds['anomaly_rows']/max(ds['total_rows'],1)*100:.1f}%")

    st.markdown("**Classification Breakdown:**")
    st.bar_chart(pd.Series(ds["class_counts"]))

    st.divider()
    st.markdown("#### Dataset Info")
    di1, di2 = st.columns(2)
    with di1:
        st.markdown(f"**Data file:** `_Clone__KPI_outcome_ext_fst_lh.csv`")
        st.markdown(f"**Source columns:** {coverage_summary['columns']}")
        st.markdown(f"**With engineered fields:** {coverage_summary['engineered_columns']}")
        st.markdown(f"**Date range:** {df_raw['wanted_date'].min().date()} → {df_raw['wanted_date'].max().date()}")
    with di2:
        if "store_nbr" in df_raw.columns:
            st.markdown(f"**Stores:** {df_raw['store_nbr'].nunique()}")
        if "dept_nbr" in df_raw.columns:
            st.markdown(f"**Departments:** {df_raw['dept_nbr'].nunique()}")
        if "scan_id" in df_raw.columns:
            st.markdown(f"**Unique SKUs:** {df_raw['scan_id'].nunique()}")

    st.markdown("#### Recent Query Log")
    recent = assistant.monitor.get_recent_queries(10)
    if recent:
        st.dataframe(pd.DataFrame(recent)[["ts","query","elapsed_sec","llm_used","error"]],
                     width="stretch")
    else:
        st.caption("No queries this session.")

    if st.button("Export Query Log"):
        p = assistant.monitor.export_log()
        st.success(f"Saved: {p}")
