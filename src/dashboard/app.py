"""Stage 7 — Streamlit Dashboard.

Public-facing dashboard with dark theme.
Pages:
  1. Overview / Current Signal
  2. Sector Rankings
  3. Regime Status
  4. Equity Curve
  5. Technical Levels (per sector)
  6. Allocation History

Usage:
    streamlit run src/dashboard/app.py
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.utils.config import (
    DATA_PROCESSED, OUTPUT_CARDS, OUTPUT_ALERTS,
    SECTORS, BENCHMARK,
    COLOUR_BG, COLOUR_SURFACE, COLOUR_ACCENT, COLOUR_RED,
    COLOUR_YELLOW, COLOUR_TEXT, COLOUR_MUTED,
    CARD_WIDTH, CARD_HEIGHT,
)

st.set_page_config(
    page_title="Sector Rotation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Global dark theme CSS ---
st.markdown(f"""
<style>
  .stApp {{ background-color: {COLOUR_BG}; color: {COLOUR_TEXT}; }}
  .stSidebar {{ background-color: {COLOUR_SURFACE}; }}
  .metric-card {{
      background: {COLOUR_SURFACE};
      border: 1px solid #30363d;
      border-radius: 8px;
      padding: 16px;
      margin: 4px 0;
  }}
  .regime-badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 4px;
      font-weight: bold;
      font-size: 1.1em;
  }}
  .risk-on  {{ background: #1a3a2a; color: {COLOUR_ACCENT}; border: 1px solid {COLOUR_ACCENT}; }}
  .risk-off {{ background: #3a1a1a; color: {COLOUR_RED}; border: 1px solid {COLOUR_RED}; }}
  .transition {{ background: #3a3a1a; color: {COLOUR_YELLOW}; border: 1px solid {COLOUR_YELLOW}; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def load_signals():
    p = DATA_PROCESSED / "signals.parquet"
    return pd.read_parquet(p) if p.exists() else None

@st.cache_data(ttl=300)
def load_regime():
    p = DATA_PROCESSED / "regime.parquet"
    return pd.read_parquet(p) if p.exists() else None

@st.cache_data(ttl=300)
def load_levels():
    p = DATA_PROCESSED / "levels.parquet"
    return pd.read_parquet(p) if p.exists() else None

@st.cache_data(ttl=300)
def load_closes():
    p = DATA_PROCESSED / "closes.parquet"
    return pd.read_parquet(p) if p.exists() else None

@st.cache_data(ttl=300)
def load_strategy_returns():
    sp = DATA_PROCESSED / "strategy_returns.parquet"
    bp = DATA_PROCESSED / "spy_returns.parquet"
    if sp.exists() and bp.exists():
        return pd.read_parquet(sp)["strategy_return"], pd.read_parquet(bp)["spy_return"]
    return None, None

@st.cache_data(ttl=300)
def load_allocation_history():
    p = DATA_PROCESSED / "allocation_history.parquet"
    return pd.read_parquet(p) if p.exists() else None

@st.cache_data(ttl=300)
def load_portfolio_state():
    p = DATA_PROCESSED / "portfolio_state.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"positions": {}, "last_eval_date": None}

@st.cache_data(ttl=300)
def load_backtest_summary():
    p = DATA_PROCESSED / "backtest_summary.parquet"
    return pd.read_parquet(p)["value"] if p.exists() else None


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

PLOT_LAYOUT = dict(
    paper_bgcolor=COLOUR_BG,
    plot_bgcolor=COLOUR_SURFACE,
    font=dict(color=COLOUR_TEXT, family="monospace"),
    xaxis=dict(gridcolor="#21262d", showgrid=True),
    yaxis=dict(gridcolor="#21262d", showgrid=True),
    margin=dict(l=50, r=20, t=40, b=40),
)


def equity_curve_chart(strat_ret: pd.Series, spy_ret: pd.Series) -> go.Figure:
    strat_eq = (1 + strat_ret).cumprod()
    spy_eq = (1 + spy_ret).cumprod()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=strat_eq.index, y=strat_eq, name="Strategy", line=dict(color=COLOUR_ACCENT, width=2)))
    fig.add_trace(go.Scatter(x=spy_eq.index, y=spy_eq, name="SPY", line=dict(color=COLOUR_MUTED, width=1.5, dash="dot")))
    fig.update_layout(title="Equity Curve (Strategy vs SPY)", yaxis_title="Growth of $1", **PLOT_LAYOUT)
    return fig


def drawdown_chart(strat_ret: pd.Series, spy_ret: pd.Series) -> go.Figure:
    def _dd(r):
        cum = (1 + r).cumprod()
        return (cum / cum.cummax() - 1) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=strat_ret.index, y=_dd(strat_ret), name="Strategy", fill="tozeroy",
                             line=dict(color=COLOUR_ACCENT), fillcolor="rgba(0,212,170,0.1)"))
    fig.add_trace(go.Scatter(x=spy_ret.index, y=_dd(spy_ret), name="SPY",
                             line=dict(color=COLOUR_RED, dash="dot")))
    fig.update_layout(title="Drawdown (%)", yaxis_title="Drawdown %", **PLOT_LAYOUT)
    return fig


def rs_heatmap(closes: pd.DataFrame, windows: dict) -> go.Figure:
    spy = closes[BENCHMARK].dropna()
    sectors = [s for s in SECTORS if s in closes.columns]
    z = []
    text = []
    for w_label, w_days in windows.items():
        row = []
        row_text = []
        for sec in sectors:
            sec_ret = closes[sec].pct_change(w_days).iloc[-1] if sec in closes.columns else np.nan
            spy_ret_val = spy.pct_change(w_days).iloc[-1]
            rs = (sec_ret / spy_ret_val) if spy_ret_val != 0 else np.nan
            row.append(rs)
            row_text.append(f"{rs:.2f}" if not np.isnan(rs) else "N/A")
        z.append(row)
        text.append(row_text)

    fig = go.Figure(go.Heatmap(
        z=z, x=sectors, y=list(windows.keys()),
        text=text, texttemplate="%{text}",
        colorscale=[[0, COLOUR_RED], [0.5, COLOUR_SURFACE], [1, COLOUR_ACCENT]],
        zmid=1.0,
        colorbar=dict(title="RS vs SPY"),
    ))
    fig.update_layout(title="Relative Strength vs SPY", **PLOT_LAYOUT)
    return fig


def allocation_area_chart(alloc_hist: pd.DataFrame) -> go.Figure:
    colors = px.colors.qualitative.Plotly
    fig = go.Figure()
    for i, sec in enumerate(SECTORS):
        if sec in alloc_hist.columns:
            fig.add_trace(go.Scatter(
                x=alloc_hist.index, y=alloc_hist[sec] * 100,
                name=sec, stackgroup="one",
                line=dict(width=0.5),
                fillcolor=colors[i % len(colors)],
            ))
    fig.update_layout(title="Sector Allocation Over Time (%)", yaxis_title="Allocation %", **PLOT_LAYOUT)
    return fig


def technical_levels_chart(ticker: str, closes: pd.DataFrame, levels_row: pd.Series) -> go.Figure:
    if ticker not in closes.columns:
        return go.Figure()

    price = closes[ticker].dropna().iloc[-252:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=price.index, y=price, name=ticker, line=dict(color=COLOUR_TEXT, width=1.5)))

    def _hline(val, name, color, dash="solid"):
        if val is not None and not np.isnan(val):
            fig.add_hline(y=val, line=dict(color=color, width=1, dash=dash),
                         annotation_text=f"{name}: ${val:.2f}", annotation_position="right")

    _hline(levels_row.get("stop_loss"), "Stop", COLOUR_RED)
    _hline(levels_row.get("target1"), "T1", COLOUR_ACCENT)
    _hline(levels_row.get("target2"), "T2", COLOUR_ACCENT, "dash")
    _hline(levels_row.get("fib_618_stop"), "Fib 61.8%", "#ff9800", "dot")
    _hline(levels_row.get("fib_382"), "Fib 38.2%", "#ffcc02", "dot")
    _hline(levels_row.get("avwap_52w_low"), "AVWAP 52W", "#9c27b0", "dash")
    _hline(levels_row.get("avwap_last_pivot"), "AVWAP Pivot", "#7c4dff", "dot")
    _hline(levels_row.get("atr_trail_stop"), "ATR Stop", "#ff5722", "dot")

    # Confluence zone shading
    stop = levels_row.get("stop_loss")
    if stop and levels_row.get("confluence_stop"):
        fig.add_hrect(y0=stop * 0.99, y1=stop * 1.01, fillcolor="rgba(255,77,109,0.1)",
                     annotation_text="Confluence Stop Zone")

    fig.update_layout(title=f"{ticker} — Technical Levels", yaxis_title="Price", **PLOT_LAYOUT)
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

page = st.sidebar.selectbox(
    "Page",
    ["Overview", "Sector Rankings", "Regime Status", "Equity Curve", "Technical Levels", "Allocation History"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Sector Rotation System**\n[github.com/thidossantos](https://github.com/thidossantos/sector-rotation)")
state = load_portfolio_state()
last_eval = state.get("last_eval_date", "never")
st.sidebar.markdown(f"Last eval: `{last_eval}`")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

signals = load_signals()
regime_df = load_regime()
levels_df = load_levels()
closes = load_closes()
strat_ret, spy_ret = load_strategy_returns()
alloc_hist = load_allocation_history()
bt_summary = load_backtest_summary()


def _no_data(name):
    st.warning(f"{name} not found. Run the pipeline first.")


if page == "Overview":
    st.title("Sector Rotation — Daily Signal")

    if regime_df is None or signals is None:
        _no_data("Signals / Regime data")
    else:
        latest_regime = regime_df["regime"].iloc[-1]
        regime_class = latest_regime.lower().replace("_", "-")
        vix = float(regime_df["vix"].iloc[-1]) if "vix" in regime_df.columns else 0
        spy_above = bool(regime_df["spy_above_ma200"].iloc[-1]) if "spy_above_ma200" in regime_df.columns else False
        hyg_rising = bool(regime_df["hyg_iei_rising"].iloc[-1]) if "hyg_iei_rising" in regime_df.columns else False

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><b>Regime</b><br><span class="regime-badge {regime_class}">{latest_regime}</span></div>', unsafe_allow_html=True)
        with col2:
            spy_str = "above" if spy_above else "BELOW"
            st.markdown(f'<div class="metric-card"><b>SPY vs 200dma</b><br>{spy_str}</div>', unsafe_allow_html=True)
        with col3:
            vix_colour = COLOUR_RED if vix >= 28 else COLOUR_ACCENT
            st.markdown(f'<div class="metric-card"><b>VIX</b><br><span style="color:{vix_colour}">{vix:.1f}</span></div>', unsafe_allow_html=True)
        with col4:
            hyg_str = "Rising" if hyg_rising else "Falling"
            st.markdown(f'<div class="metric-card"><b>HYG/IEI</b><br>{hyg_str}</div>', unsafe_allow_html=True)

        st.markdown("---")

        # Top 3
        latest_signals = signals.iloc[-1]
        rank_data = {}
        for sec in SECTORS:
            rank_col = f"{sec}_rank"
            score_col = f"{sec}_score"
            if rank_col in latest_signals.index and not pd.isna(latest_signals[rank_col]):
                rank_data[sec] = {"rank": latest_signals[rank_col], "score": latest_signals.get(score_col, 0)}

        sorted_secs = sorted(rank_data.items(), key=lambda x: x[1]["rank"])[:3]

        st.subheader("Top 3 Sectors")
        cols = st.columns(3)
        for i, (sec, data) in enumerate(sorted_secs):
            with cols[i]:
                lvl = levels_df.loc[sec] if levels_df is not None and sec in levels_df.index else pd.Series()
                close_val = float(lvl.get("close", 0)) if not lvl.empty else 0
                stop_val = float(lvl.get("stop_loss", 0)) if not lvl.empty and not pd.isna(lvl.get("stop_loss")) else 0
                t1_val = float(lvl.get("target1", 0)) if not lvl.empty and not pd.isna(lvl.get("target1")) else 0
                st.metric(f"#{int(data['rank'])} {sec}", f"${close_val:.2f}" if close_val else "—")
                if stop_val:
                    st.caption(f"Stop: ${stop_val:.2f} | T1: ${t1_val:.2f}" if t1_val else f"Stop: ${stop_val:.2f}")

        # Performance strip
        if strat_ret is not None and spy_ret is not None:
            st.markdown("---")
            st.subheader("Performance vs SPY")
            def _wret(r, n):
                return float((1 + r.iloc[-n:]).prod() - 1) if len(r) >= n else 0

            p1, p2, p3, p4, p5, p6 = st.columns(6)
            p1.metric("Strategy 1W", f"{_wret(strat_ret, 5):+.1%}")
            p2.metric("SPY 1W", f"{_wret(spy_ret, 5):+.1%}")
            p3.metric("Strategy 1M", f"{_wret(strat_ret, 21):+.1%}")
            p4.metric("SPY 1M", f"{_wret(spy_ret, 21):+.1%}")
            ytd_start = pd.Timestamp(date.today().year, 1, 1)
            s_ytd = strat_ret[strat_ret.index >= ytd_start]
            sp_ytd = spy_ret[spy_ret.index >= ytd_start]
            p5.metric("Strategy YTD", f"{float((1+s_ytd).prod()-1):+.1%}" if not s_ytd.empty else "—")
            p6.metric("SPY YTD", f"{float((1+sp_ytd).prod()-1):+.1%}" if not sp_ytd.empty else "—")


elif page == "Sector Rankings":
    st.title("Sector Rankings")
    if signals is None:
        _no_data("Signals")
    else:
        latest = signals.iloc[-1]
        rows = []
        for sec in SECTORS:
            row = {"Sector": sec}
            for col_suffix in ["_rank", "_score", "_rsi", "_rsi_ob", "_obv_adj", "_macd_mult"]:
                col = f"{sec}{col_suffix}"
                row[col_suffix.lstrip("_").replace("_", " ").title()] = latest.get(col)
            rows.append(row)

        df_rank = pd.DataFrame(rows).sort_values("Rank")
        df_rank["Rank"] = df_rank["Rank"].apply(lambda x: int(x) if not pd.isna(x) else "—")
        df_rank["Score"] = df_rank["Score"].apply(lambda x: f"{x:.3f}" if not pd.isna(x) else "—")
        df_rank["Rsi"] = df_rank["Rsi"].apply(lambda x: f"{x:.1f}" if not pd.isna(x) else "—")
        df_rank["Rsi Ob"] = df_rank["Rsi Ob"].apply(lambda x: "OB" if x else "" if not pd.isna(x) else "—")
        df_rank["Obv Adj"] = df_rank["Obv Adj"].apply(lambda x: f"{int(x):+d}" if not pd.isna(x) else "—")
        df_rank["Macd Mult"] = df_rank["Macd Mult"].apply(lambda x: f"{x:.2f}" if not pd.isna(x) else "—")

        st.dataframe(df_rank, use_container_width=True, hide_index=True)

        # RS Heatmap
        if closes is not None:
            st.subheader("Relative Strength Heatmap")
            from src.utils.config import MOM_WINDOWS
            fig = rs_heatmap(closes, {k: v for k, v in MOM_WINDOWS.items() if k != "12m"})
            st.plotly_chart(fig, use_container_width=True)


elif page == "Regime Status":
    st.title("Market Regime")
    if regime_df is None:
        _no_data("Regime data")
    else:
        latest = regime_df.iloc[-1]
        regime = latest["regime"]

        regime_class = regime.lower().replace("_", "-")
        st.markdown(f'<h2 class="regime-badge {regime_class}">{regime}</h2>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("SPY vs 200dma", "Above" if latest.get("spy_above_ma200") else "BELOW")
        with col2:
            st.metric("VIX", f"{latest.get('vix', 0):.1f}", delta=f"Threshold: 28")
        with col3:
            st.metric("HYG/IEI", "Rising" if latest.get("hyg_iei_rising") else "Falling")

        # Regime history chart
        regime_codes = {RISK_ON: 1, "TRANSITION": 0, RISK_OFF: -1}
        regime_series = regime_df["regime"].map({"RISK_ON": 1, "TRANSITION": 0, "RISK_OFF": -1})
        fig = go.Figure(go.Scatter(
            x=regime_df.index, y=regime_series,
            fill="tozeroy", line=dict(color=COLOUR_ACCENT),
            fillcolor="rgba(0,212,170,0.15)",
        ))
        fig.update_layout(title="Regime History", yaxis=dict(tickvals=[-1, 0, 1], ticktext=["Risk-Off", "Transition", "Risk-On"]), **PLOT_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

        # VIX history
        if "vix" in regime_df.columns:
            fig_vix = go.Figure(go.Scatter(x=regime_df.index, y=regime_df["vix"], name="VIX", line=dict(color=COLOUR_YELLOW)))
            fig_vix.add_hline(y=28, line=dict(color=COLOUR_RED, dash="dash"), annotation_text="VIX=28 threshold")
            fig_vix.update_layout(title="VIX History", **PLOT_LAYOUT)
            st.plotly_chart(fig_vix, use_container_width=True)


elif page == "Equity Curve":
    st.title("Equity Curve & Drawdown")
    if strat_ret is None:
        _no_data("Backtest results (run Stage 5)")
    else:
        st.plotly_chart(equity_curve_chart(strat_ret, spy_ret), use_container_width=True)
        st.plotly_chart(drawdown_chart(strat_ret, spy_ret), use_container_width=True)

        if bt_summary is not None:
            st.subheader("Backtest Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Strategy Sharpe", f"{bt_summary.get('strategy_sharpe', 0):.2f}")
                st.metric("Strategy Max DD", f"{bt_summary.get('strategy_max_dd', 0):.1%}")
                st.metric("Strategy Ann. Return", f"{bt_summary.get('strategy_annual_return', 0):.1%}")
            with col2:
                st.metric("SPY Sharpe", f"{bt_summary.get('spy_sharpe', 0):.2f}")
                st.metric("SPY Max DD", f"{bt_summary.get('spy_max_dd', 0):.1%}")
                st.metric("SPY Ann. Return", f"{bt_summary.get('spy_annual_return', 0):.1%}")
            with col3:
                st.metric("MC 5th-pct Sharpe", f"{bt_summary.get('mc_sharpe_p5', 0):.2f}")
                st.metric("WF OOS Sharpe", f"{bt_summary.get('wf_oos_sharpe_mean', 0):.2f}")
                gate = bt_summary.get("gate_passed", False)
                st.metric("Go-Live Gate", "PASS" if gate else "FAIL")


elif page == "Technical Levels":
    st.title("Technical Levels")
    if levels_df is None or closes is None:
        _no_data("Levels / price data")
    else:
        selected = st.selectbox("Select sector", SECTORS)
        if selected in levels_df.index:
            lvl_row = levels_df.loc[selected]
            fig = technical_levels_chart(selected, closes, lvl_row)
            st.plotly_chart(fig, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Current Close", f"${float(lvl_row.get('close', 0)):.2f}")
                st.metric("Stop Loss", f"${float(lvl_row.get('stop_loss', 0)):.2f}" if not pd.isna(lvl_row.get("stop_loss")) else "—")
            with col2:
                st.metric("Target 1", f"${float(lvl_row.get('target1', 0)):.2f}" if not pd.isna(lvl_row.get("target1")) else "—")
                st.metric("Target 2", f"${float(lvl_row.get('target2', 0)):.2f}" if not pd.isna(lvl_row.get("target2")) else "—")
            with col3:
                st.metric("ATR(14)", f"${float(lvl_row.get('atr', 0)):.2f}")
                st.metric("Confluence Stop", "Yes" if lvl_row.get("confluence_stop") else "No")


elif page == "Allocation History":
    st.title("Sector Allocation History")
    if alloc_hist is None:
        _no_data("Allocation history (run Stage 5)")
    else:
        st.plotly_chart(allocation_area_chart(alloc_hist), use_container_width=True)

        # Current positions table
        st.subheader("Current Positions")
        positions = state.get("positions", {})
        if positions and closes is not None:
            rows = []
            for sec, pos in positions.items():
                curr_close = float(closes[sec].iloc[-1]) if sec in closes.columns else 0
                entry = pos.get("entry_price") or 0
                pnl_pct = (curr_close / entry - 1) * 100 if entry > 0 else 0
                rows.append({
                    "Sector": sec,
                    "Entry Date": pos.get("entry_date", "—"),
                    "Entry Price": f"${entry:.2f}" if entry else "—",
                    "Current Price": f"${curr_close:.2f}" if curr_close else "—",
                    "P&L %": f"{pnl_pct:+.1f}%",
                    "Stop": f"${pos['stop_loss']:.2f}" if pos.get("stop_loss") else "—",
                    "Target": f"${pos['target1']:.2f}" if pos.get("target1") else "—",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No current positions or price data unavailable.")
