"""
Streamlit Dashboard – Stock Intelligence Advisor
==================================================
Real-time, auto-refreshing UI with:
  • Live quote tiles with color-coded change %
  • Statistical analysis panels (all test results)
  • Sentiment heatmap per ticker
  • Multi-step prediction arrows
  • Recommendations with confidence gauges
  • Risk matrices
  • News feed with sentiment scores
  • Plotly price charts with Bollinger Bands, MACD, RSI
"""

import os
import sys
import time
import threading
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Project root on path ─────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from core.orchestrator import RecommendationOrchestrator, TickerReport
from core.data_feed import Quote, NewsItem
from core.statistical_engine import FullStatAnalysis
from core.ai_engine import Recommendation, RiskLevel


# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="📈 Stock Intelligence Advisor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  .ticker-card {
    border-radius: 12px; padding: 16px 20px;
    margin: 6px 0; font-family: monospace;
  }
  .bull { background: linear-gradient(135deg, #0d3b1f 0%, #1a5c35 100%); border-left: 4px solid #00e676; }
  .bear { background: linear-gradient(135deg, #3b0d0d 0%, #5c1a1a 100%); border-left: 4px solid #ff5252; }
  .neutral { background: linear-gradient(135deg, #1a1f2e 0%, #252b3b 100%); border-left: 4px solid #546e7a; }
  .rec-strong-buy  { color: #00e676; font-weight: 900; font-size: 1.3em; }
  .rec-buy         { color: #69f0ae; font-weight: 700; font-size: 1.1em; }
  .rec-hold        { color: #ffd740; font-weight: 600; }
  .rec-sell        { color: #ff6e40; font-weight: 700; font-size: 1.1em; }
  .rec-strong-sell { color: #ff1744; font-weight: 900; font-size: 1.3em; }
  .risk-low      { color: #00e676; }
  .risk-moderate { color: #ffd740; }
  .risk-high     { color: #ff6e40; }
  .risk-extreme  { color: #ff1744; }
  .stat-pass { color: #69f0ae; }
  .stat-fail { color: #ff5252; }
  .news-item { border-bottom: 1px solid #2a2a3e; padding: 8px 0; font-size: 0.85em; }
  .metric-label { color: #90a4ae; font-size: 0.75em; text-transform: uppercase; letter-spacing: 1px; }
  .metric-value { color: #eceff1; font-size: 1.1em; font-weight: 600; }
  div[data-testid="stMetricValue"] { font-size: 1.3rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Session State – Start Orchestrator Once
# ─────────────────────────────────────────────────────────────

@st.cache_resource
def get_orchestrator() -> RecommendationOrchestrator:
    orch = RecommendationOrchestrator()
    orch.start()
    return orch


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

ACTION_CSS = {
    "STRONG BUY":  "rec-strong-buy",
    "BUY":         "rec-buy",
    "HOLD":        "rec-hold",
    "SELL":        "rec-sell",
    "STRONG SELL": "rec-strong-sell",
}

RISK_CSS = {
    "LOW": "risk-low", "MODERATE": "risk-moderate",
    "HIGH": "risk-high", "EXTREME": "risk-extreme",
}

ACTION_EMOJI = {
    "STRONG BUY": "🚀", "BUY": "📈", "HOLD": "⏸",
    "SELL": "📉", "STRONG SELL": "🔻"
}

def fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"

def fmt_price(v: float) -> str:
    return f"${v:,.2f}"

def card_class(change_pct: float) -> str:
    if change_pct > 0.3:   return "bull"
    if change_pct < -0.3:  return "bear"
    return "neutral"

def confidence_color(c: float) -> str:
    if c >= 0.75: return "#00e676"
    if c >= 0.50: return "#ffd740"
    return "#ff6e40"


# ─────────────────────────────────────────────────────────────
# Chart Builder
# ─────────────────────────────────────────────────────────────

def build_price_chart(ticker: str, df: pd.DataFrame,
                       rec: Optional[Recommendation] = None) -> go.Figure:
    """Candlestick + Bollinger Bands + MACD + RSI – 3-panel chart."""
    if df.empty or len(df) < 10:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient data", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False, font_color="gray")
        return fig

    df = df.copy().tail(120)
    close = df["Close"]

    # Bollinger Bands (20, 2)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_up  = sma20 + 2 * std20
    bb_low = sma20 - 2 * std20

    # EMA 12, 26
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    signal_line = macd.ewm(span=9, adjust=False).mean()
    hist_macd = macd - signal_line

    # RSI 14
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.rolling(14).mean()
    avg_l = loss.rolling(14).mean()
    rs    = avg_g / (avg_l + 1e-9)
    rsi   = 100 - 100 / (1 + rs)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20],
        vertical_spacing=0.03,
        subplot_titles=[f"{ticker} – Price & Bollinger Bands", "MACD", "RSI (14)"]
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"],  close=df["Close"],
        name="Price", increasing_line_color="#00e676",
        decreasing_line_color="#ff5252"
    ), row=1, col=1)

    # BB
    fig.add_trace(go.Scatter(x=df.index, y=bb_up, name="BB Upper",
                              line=dict(color="#546e7a", dash="dash", width=1),
                              showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=bb_low, name="BB Lower",
                              line=dict(color="#546e7a", dash="dash", width=1),
                              fill="tonexty", fillcolor="rgba(84,110,122,0.08)",
                              showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=sma20, name="SMA 20",
                              line=dict(color="#ffd740", width=1),
                              showlegend=False), row=1, col=1)

    # Recommendation lines
    if rec and rec.entry_price > 0:
        for price, label, color in [
            (rec.target_price, f"Target {fmt_price(rec.target_price)}", "#00e676"),
            (rec.stop_loss,    f"Stop   {fmt_price(rec.stop_loss)}",    "#ff5252"),
            (rec.entry_price,  f"Entry  {fmt_price(rec.entry_price)}",  "#ffd740"),
        ]:
            fig.add_hline(y=price, line_dash="dot", line_color=color,
                          annotation_text=label, annotation_position="right",
                          row=1, col=1)

    # MACD
    colors_hist = ["#00e676" if v >= 0 else "#ff5252" for v in hist_macd]
    fig.add_trace(go.Bar(x=df.index, y=hist_macd, name="MACD Hist",
                          marker_color=colors_hist, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=macd, name="MACD",
                              line=dict(color="#82b1ff", width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=signal_line, name="Signal",
                              line=dict(color="#ff80ab", width=1.5)), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI",
                              line=dict(color="#b39ddb", width=2)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ff5252",
                  line_width=1, row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#00e676",
                  line_width=1, row=3, col=1)

    fig.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font_color="#eceff1", height=600,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
    )
    for i in range(1, 4):
        fig.update_xaxes(gridcolor="#1f2937", row=i, col=1)
        fig.update_yaxes(gridcolor="#1f2937", row=i, col=1)
    return fig


def build_stat_radar(stat: FullStatAnalysis) -> go.Figure:
    """Spider/radar chart of key risk metrics (normalized)."""
    r = stat.risk
    vol_norm  = max(0, min(1, 1 - r.volatility_annualized / 0.6))
    sharpe_n  = max(0, min(1, (r.sharpe + 2) / 5))
    dd_norm   = max(0, min(1, 1 - abs(r.max_drawdown) / 0.5))
    mom_n     = max(0, min(1, (stat.momentum_score + 100) / 200))
    bull_n    = stat.prediction_band.get("conf_pct", 50) / 100
    sortino_n = max(0, min(1, (r.sortino + 2) / 5))

    categories = ["Volatility\n(lower=better)", "Sharpe",
                  "Max DD\n(lower=better)", "Momentum",
                  "Bull Prob.", "Sortino"]
    values     = [vol_norm, sharpe_n, dd_norm, mom_n, bull_n, sortino_n]
    values     += [values[0]]  # close loop
    categories += [categories[0]]

    fig = go.Figure(go.Scatterpolar(
        r=values, theta=categories, fill="toself",
        line_color="#00e676", fillcolor="rgba(0,230,118,0.15)",
        name=stat.ticker
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#0e1117",
            radialaxis=dict(visible=True, range=[0, 1],
                            gridcolor="#2a2a3e", linecolor="#2a2a3e"),
            angularaxis=dict(gridcolor="#2a2a3e", linecolor="#2a2a3e"),
        ),
        paper_bgcolor="#0e1117", font_color="#eceff1",
        showlegend=False, height=350,
        margin=dict(l=50, r=50, t=30, b=30)
    )
    return fig


def build_sentiment_bar(reports: Dict[str, TickerReport]) -> go.Figure:
    """Horizontal sentiment bar for all tickers."""
    tickers, scores, colors = [], [], []
    for t, r in sorted(reports.items()):
        if r.sentiment:
            tickers.append(t)
            s = r.sentiment.overall_score
            scores.append(s)
            colors.append("#00e676" if s > 0.1 else "#ff5252" if s < -0.1 else "#ffd740")

    if not tickers:
        return go.Figure()

    fig = go.Figure(go.Bar(
        x=scores, y=tickers, orientation="h",
        marker_color=colors, text=[f"{s:+.2f}" for s in scores],
        textposition="outside"
    ))
    fig.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font_color="#eceff1", height=max(200, len(tickers) * 40),
        xaxis=dict(range=[-1.1, 1.1], gridcolor="#1f2937",
                   title="Sentiment Score"),
        yaxis=dict(gridcolor="#1f2937"),
        margin=dict(l=10, r=40, t=10, b=30),
        title="News Sentiment by Ticker"
    )
    fig.add_vline(x=0, line_color="#546e7a", line_width=1)
    return fig


def build_risk_heatmap(reports: Dict[str, TickerReport]) -> go.Figure:
    """Color-coded table of risk scores vs reward potential."""
    rows = []
    for t, r in reports.items():
        if r.stat and r.recommendation:
            rows.append({
                "Ticker": t,
                "Risk Score": r.risk.score if r.risk else 0,
                "Confidence": r.recommendation.confidence,
                "Momentum": r.stat.momentum_score,
                "Sharpe": r.stat.risk.sharpe,
                "Action": r.recommendation.action,
            })
    if not rows:
        return go.Figure()

    df = pd.DataFrame(rows)
    sizes = [abs(m) + 10 if np.isfinite(m) else 10 for m in df["Momentum"]]
    fig = px.scatter(
        df, x="Risk Score", y="Confidence",
        size=sizes,
        color="Action",
        text="Ticker",
        color_discrete_map={
            "STRONG BUY": "#00e676", "BUY": "#69f0ae",
            "HOLD": "#ffd740",
            "SELL": "#ff6e40", "STRONG SELL": "#ff1744"
        },
        title="Risk vs Confidence Matrix",
    )
    fig.update_traces(textposition="top center", textfont_color="#eceff1")
    fig.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font_color="#eceff1", height=350,
        xaxis=dict(range=[0, 1], gridcolor="#1f2937", title="Risk Score →"),
        yaxis=dict(range=[0, 1], gridcolor="#1f2937", title="Confidence →"),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


def build_correlation_heatmap(orch: RecommendationOrchestrator) -> go.Figure:
    """Pearson correlation matrix across watchlist daily returns."""
    ret_dict = {}
    for t in orch.watchlist:
        prices = orch.state.get_prices(t)
        if len(prices) >= 20:
            ret_dict[t] = np.diff(np.log(prices[-60:] + 1e-12))
    if len(ret_dict) < 2:
        return go.Figure()
    min_len = min(len(v) for v in ret_dict.values())
    aligned = {k: v[-min_len:] for k, v in ret_dict.items()}
    corr = orch.stat_engine.correlation_matrix(aligned)
    fig = px.imshow(
        corr.round(2),
        text_auto=True,
        color_continuous_scale="RdYlGn",
        zmin=-1, zmax=1,
        title="Cross-Asset Return Correlation Matrix (Pearson)",
    )
    fig.update_layout(
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        font_color="#eceff1", height=420,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Render Functions
# ─────────────────────────────────────────────────────────────

def render_header(orch: RecommendationOrchestrator):
    snap = orch.state.get_snapshot()
    status = orch.get_news_provider_status()
    local_ts = snap.fetched_at.replace(tzinfo=timezone.utc).astimezone().strftime("%H:%M:%S")
    col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
    with col1:
        st.markdown("## 📈 Stock Intelligence Advisor")
        st.caption(
            f"🕐 Last update: {local_ts} | "
            f"NewsData.io: {status['newsdata']} | "
            f"AI: {status['gemini']}"
        )
    with col2:
        st.metric("VIX", f"{snap.vix:.1f}",
                  delta=None, help="CBOE Volatility Index – Fear gauge")
    with col3:
        st.metric("S&P 500", fmt_pct(snap.sp500_return * 100),
                  delta=fmt_pct(snap.sp500_return * 100))
    with col4:
        st.metric("Watchlist", len(orch.watchlist))
    with col5:
        st.metric("News Items", len(snap.news))


def render_ticker_grid(reports: Dict[str, TickerReport]):
    """Top row: live price tiles."""
    tickers = list(reports.keys())
    cols = st.columns(min(len(tickers), 5))
    for i, ticker in enumerate(tickers[:10]):
        col = cols[i % 5]
        r = reports[ticker]
        q = r.quote
        rec = r.recommendation
        with col:
            if q:
                chg = q.change_pct
                css = card_class(chg)
                action = rec.action if rec else "—"
                emoji = ACTION_EMOJI.get(action, "⏸")
                st.markdown(f"""
<div class="ticker-card {css}">
  <div style="font-size:1.4em;font-weight:900">{ticker}</div>
  <div style="font-size:1.6em">{fmt_price(q.price)}</div>
  <div style="font-size:1em">{fmt_pct(chg)}</div>
  <div style="margin-top:6px;font-size:0.85em">{emoji} {action}</div>
</div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
<div class="ticker-card neutral">
  <div style="font-size:1.4em;font-weight:900">{ticker}</div>
  <div style="color:#546e7a">Loading…</div>
</div>""", unsafe_allow_html=True)


def render_recommendation_panel(r: TickerReport):
    """Full recommendation for a selected ticker."""
    rec = r.recommendation
    q   = r.quote
    stat = r.stat

    if not q:
        st.info("Waiting for quote data …")
        return

    # Header
    action = rec.action if rec else "ANALYZING"
    css_class = ACTION_CSS.get(action, "rec-hold")
    emoji = ACTION_EMOJI.get(action, "⏳")
    st.markdown(f"""
<div style="text-align:center;padding:20px;background:#1a1f2e;border-radius:16px;margin-bottom:20px">
  <div class="{css_class}">{emoji} {action}</div>
  <div style="color:#90a4ae;margin-top:4px">for {r.ticker}</div>
</div>""", unsafe_allow_html=True)

    if rec:
        # Key metrics
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Entry",     fmt_price(rec.entry_price))
        c2.metric("Target",    fmt_price(rec.target_price),
                  delta=fmt_pct(((rec.target_price / (rec.entry_price or 1)) - 1) * 100))
        c3.metric("Stop Loss", fmt_price(rec.stop_loss),
                  delta=fmt_pct(((rec.stop_loss / (rec.entry_price or 1)) - 1) * 100))
        c4.metric("Position",  f"{rec.position_size_pct:.1f}%")
        c5.metric("R:R Ratio", f"{rec.risk_reward_ratio:.2f}x")

        # Confidence gauge
        st.markdown("**Confidence**")
        conf_pct = int(rec.confidence * 100)
        st.progress(conf_pct)
        st.caption(f"{conf_pct}% — {rec.risk_level.name} Risk")

        # Risk factors & Multi-Level Breakdown
        risk = rec.risk_level
        risk_css = RISK_CSS.get(risk.name, "risk-moderate")
        st.markdown(f"**Multi-Level Risk Level:** <span class='{risk_css}'>{risk.name}</span> "
                    f"(score={risk.score:.2f})",
                    unsafe_allow_html=True)
        if risk.breakdown:
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("L1 Asset Risk", f"{risk.breakdown.get('asset', 0):.3f}")
            rc2.metric("L2 Regime Risk", f"{risk.breakdown.get('regime', 0):.3f}")
            rc3.metric("L3 Macro Risk", f"{risk.breakdown.get('macro', 0):.3f}")
        for factor in risk.factors:
            st.markdown(f"  • {factor}")

        # Decision Balancing
        if rec.decision_balance:
            with st.expander("⚖️ Adaptive Decision Balancing", expanded=True):
                db = rec.decision_balance
                dc1, dc2, dc3, dc4, dc5 = st.columns(5)
                dc1.metric("Momentum", f"{db.get('momentum_signal', 0):+.2f}")
                dc2.metric("Z-Reversion", f"{db.get('z_reversion_signal', 0):+.2f}")
                dc3.metric("Stat Quality", f"{db.get('statistical_signal', 0):+.2f}")
                dc4.metric("Sentiment", f"{db.get('sentiment_signal', 0):+.2f}")
                dc5.metric("Balanced Score", f"{db.get('balanced_score', 0):+.1f}")

        # Predictions
        st.markdown("### 🔮 Multi-Step Predictions")
        pred_cols = st.columns(len(rec.predictions) or 3)
        for i, pred in enumerate(rec.predictions):
            with pred_cols[i]:
                direction_emoji = {"up": "🔺", "down": "🔻", "flat": "➡"}.get(pred.direction, "➡")
                st.markdown(f"**{pred.horizon}**")
                st.markdown(f"{direction_emoji} {fmt_price(pred.target_price)}")
                st.caption(f"Conf: {pred.confidence:.0%}")
                st.caption(pred.rationale[:80] + "…" if len(pred.rationale) > 80 else pred.rationale)

        # Sentiment
        if r.sentiment:
            sent = r.sentiment
            sent_color = "#00e676" if sent.overall_score > 0 else "#ff5252" if sent.overall_score < 0 else "#ffd740"
            st.markdown(f"### 📰 Sentiment: "
                        f"<span style='color:{sent_color}'>{sent.overall_score:+.2f}</span> "
                        f"({sent.news_count} articles)",
                        unsafe_allow_html=True)
            st.caption(sent.summary)
            if sent.catalysts:
                st.markdown("**Catalysts:** " + " | ".join(sent.catalysts[:3]))
            if sent.risks_mentioned:
                st.markdown("**Risks:** " + " | ".join(sent.risks_mentioned[:3]))

        # Reasoning (expandable)
        with st.expander("🧠 AI / Quantitative Reasoning Chain"):
            st.markdown(rec.reasoning or "No reasoning available.")

    # Statistics panel
    if stat:
        render_statistics(stat)


def render_statistics(stat: FullStatAnalysis):
    """Render all statistical test results."""
    st.markdown("### 📊 Statistical Analysis")
    r = stat.risk

    # Risk metrics grid
    with st.expander("📐 Risk Metrics", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sharpe Ratio",   f"{r.sharpe:.3f}")
        c2.metric("Sortino Ratio",  f"{r.sortino:.3f}")
        c3.metric("Calmar Ratio",   f"{r.calmar_ratio:.3f}")
        c4.metric("Max Drawdown",   f"{r.max_drawdown:.2%}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("VaR (95%)",     f"{r.var_95:.2%}")
        c6.metric("CVaR (95%)",    f"{r.cvar_95:.2%}")
        c7.metric("Annualized Vol", f"{r.volatility_annualized:.2%}")
        c8.metric("Beta",          f"{r.beta:.2f}" if r.beta is not None else "N/A")

        c9, c10, c11, c12 = st.columns(4)
        c9.metric("Skewness",    f"{r.skewness:.3f}")
        c10.metric("Kurtosis",   f"{r.kurtosis:.3f}")
        c11.metric("Momentum",   f"{stat.momentum_score:.1f}")
        c12.metric("Z-Score",    f"{stat.z_score_current:.3f}")

    # Statistical tests
    with st.expander("🔬 Statistical Tests", expanded=True):
        tests = [
            ("Normality Test",   stat.normality,        "normal_check"),
            ("One-Sample Z-Test",stat.z_test_mean,      "mean_check"),
            ("t-Test vs Market", stat.t_test_vs_market, "alpha_check"),
        ]
        if stat.f_test_variance:
            tests.append(("F-Test (Variance)", stat.f_test_variance, "var_check"))
        if stat.anova_result:
            tests.append(("ANOVA (Regimes)",   stat.anova_result,    "regime_check"))
        if stat.chi_sq_trend:
            tests.append(("Chi-Squared",       stat.chi_sq_trend,    "serial_check"))

        for name, test, mode in tests:
            sig = test.significant
            if mode == "normal_check":
                is_good = not sig
            elif mode == "regime_check":
                is_good = not sig
            elif mode == "alpha_check":
                is_good = (not sig) or ("outperforms" in test.interpretation.lower())
            elif mode == "var_check":
                is_good = (not sig) or (test.statistic <= 1.0)
            else:
                is_good = True

            icon = "✅" if is_good else "⚠️"
            css  = "stat-pass" if is_good else "stat-fail"
            with st.container():
                st.markdown(
                    f"{icon} **{name}** — "
                    f"<span class='{css}'>{test.interpretation}</span>",
                    unsafe_allow_html=True
                )
                st.caption(
                    f"Statistic={test.statistic:.4f} | "
                    f"p-value={test.p_value:.4f} | "
                    f"α={test.alpha}"
                )

        # ADF
        adf = stat.stationarity_adf
        icon2 = "✅" if adf["stationary"] else "ℹ️"
        st.markdown(
            f"{icon2} **Stationarity (ADF approx)** — "
            f"AR(1)={adf['ar1_coeff']:.4f} | t={adf.get('df_t_stat', 0):.2f} | "
            f"{'Stationary (mean-reverting)' if adf['stationary'] else 'Non-stationary (random walk)'}",
            unsafe_allow_html=True
        )

    # Monte Carlo forecast
    with st.expander("🎯 Price Forecast (5-day MC)"):
        pred = stat.prediction_band
        if pred.get("mid", 0) > 0:
            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("Low (5th pct)",  fmt_price(pred["low"]))
            fc2.metric("Median",         fmt_price(pred["mid"]))
            fc3.metric("High (95th pct)",fmt_price(pred["high"]))
            fc4.metric("Bull Prob.",     f"{pred.get('conf_pct', 0):.1f}%")


def render_news_feed(news: List[NewsItem], watchlist: List[str],
                      filter_ticker: Optional[str] = None):
    """News feed with sentiment tags and provider badges."""
    st.markdown("### 📰 Real-Time News Feed")
    if filter_ticker:
        items = [n for n in news if filter_ticker in n.tickers_mentioned]
    else:
        items = news

    if not items:
        st.info("No news yet – fetching …")
        return

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    for item in items[:30]:
        sent_color = ("#00e676" if item.sentiment_score > 0.1
                      else "#ff5252" if item.sentiment_score < -0.1 else "#ffd740")
        tickers_str = ", ".join(item.tickers_mentioned) if item.tickers_mentioned else "general"
        age_secs = max(0, int((now_utc - item.published).total_seconds()))
        age_str = (f"{age_secs // 60}m ago" if age_secs < 3600
                   else f"{age_secs // 3600}h ago")
        title_text = item.title[:110] + ("…" if len(item.title) > 110 else "")
        title_html = (
            f"<a href='{item.url}' target='_blank' style='color:#eceff1;text-decoration:none'>"
            f"<strong>{title_text}</strong></a>"
            if item.url else f"<strong>{title_text}</strong>"
        )
        badge = item.provider_tag.upper()
        st.markdown(f"""
<div class="news-item">
  <span style="color:{sent_color}">●</span>
  <span style="color:#82b1ff;font-size:0.8em">[{badge}]</span>
  {title_html}<br>
  <span style="color:#90a4ae">{item.source} · {age_str} · sent={item.sentiment_score:+.2f} · {tickers_str}</span>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────

def _render_live_content(orch: RecommendationOrchestrator,
                         selected_ticker: str,
                         show_news_filter: bool):
    reports = orch.get_reports()
    snap = orch.state.get_snapshot()
    cal = orch.get_calibration_summary()

    # ── Main Content ─────────────────────────────────────────
    render_header(orch)
    top_buys = orch.get_top_recommendations(3, ["STRONG BUY", "BUY"])
    top_sells = orch.get_top_recommendations(3, ["STRONG SELL", "SELL"])
    b1, b2, b3 = st.columns([2, 2, 1])
    with b1:
        buys_txt = ", ".join(
            f"**{r.ticker}** ({fmt_price(r.recommendation.target_price)}, {r.recommendation.confidence:.0%})"
            for r in top_buys
        ) or "None yet"
        st.markdown(f"🏆 **Top BUY:** {buys_txt}")
    with b2:
        sells_txt = ", ".join(
            f"**{r.ticker}** ({fmt_price(r.recommendation.stop_loss)}, {r.recommendation.confidence:.0%})"
            for r in top_sells
        ) or "None yet"
        st.markdown(f"⚠️ **Top SELL:** {sells_txt}")
    with b3:
        st.markdown(
            f"🔄 **Cycle:** #{orch._cycle_count} · "
            f"**Hit:** {cal['hit_rate']:.0%} ({cal['samples']})"
        )
    st.markdown("---")

    # Ticker grid
    render_ticker_grid(reports)
    st.markdown("---")

    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Analysis", "📈 Chart", "🗺 Overview", "📰 News", "🔬 Statistics"
    ])

    sel_report = reports.get(selected_ticker)

    with tab1:
        if sel_report:
            render_recommendation_panel(sel_report)
        else:
            st.info("Loading analysis …")

    with tab2:
        st.markdown(f"#### {selected_ticker} – Price Chart")
        hist = orch.state.get_historical_df(selected_ticker)
        rec = sel_report.recommendation if sel_report else None
        fig = build_price_chart(selected_ticker, hist, rec)
        st.plotly_chart(fig, width="stretch", key="price_chart")

        # Stat radar
        if sel_report and sel_report.stat:
            st.plotly_chart(build_stat_radar(sel_report.stat), width="stretch", key="stat_radar")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            sent_fig = build_sentiment_bar(reports)
            if sent_fig.data:
                st.plotly_chart(sent_fig, width="stretch", key="sentiment_bar")
            else:
                st.info("Collecting sentiment scores across watchlist …")
        with c2:
            risk_fig = build_risk_heatmap(reports)
            if risk_fig.data:
                st.plotly_chart(risk_fig, width="stretch", key="risk_heatmap")
            else:
                st.info("Computing risk vs confidence matrix …")

        corr_fig = build_correlation_heatmap(orch)
        if corr_fig.data:
            st.plotly_chart(corr_fig, width="stretch", key="correlation_heatmap")

        # Summary table
        rows = []
        for t, r in reports.items():
            q = r.quote
            rec = r.recommendation
            stat = r.stat
            if q:
                rows.append({
                    "Ticker": t,
                    "Price": fmt_price(q.price),
                    "Change": fmt_pct(q.change_pct),
                    "Action": rec.action if rec else "—",
                    "Conf%": f"{rec.confidence:.0%}" if rec else "—",
                    "Target": fmt_price(rec.target_price) if rec else "—",
                    "Risk": r.risk.name if r.risk else "—",
                    "Momentum": f"{stat.momentum_score:.0f}" if stat else "—",
                    "Sharpe": f"{stat.risk.sharpe:.2f}" if stat else "—",
                    "Sentiment": f"{r.sentiment.overall_score:+.2f}" if r.sentiment else "—",
                })
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, width="stretch", height=400, key="overview_summary_table")

    with tab4:
        filter_t = selected_ticker if show_news_filter else None
        render_news_feed(snap.news, orch.watchlist, filter_t)

    with tab5:
        if sel_report and sel_report.stat:
            render_statistics(sel_report.stat)
        else:
            st.info("Statistical analysis loading …")


def main():
    orch = get_orchestrator()

    # ── Sidebar ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Controls")
        selected_ticker = st.selectbox(
            "Analyze Ticker", orch.watchlist,
            help="Select a ticker for detailed analysis"
        )
        st.markdown("---")
        refresh_rate = st.slider("UI Refresh (sec)", 5, 60, 15)
        auto_refresh = st.checkbox("Auto-refresh UI", value=True)
        show_news_filter = st.checkbox("Filter news by ticker", value=False)
        if st.button("🔄 Refresh Now"):
            st.rerun()
        st.markdown("---")
        st.markdown(f"**Risk Profile:** {orch.risk_profile.title()}")
        st.markdown(f"**Portfolio:** {fmt_price(orch.portfolio_size)}")

    if auto_refresh:
        live_panel = st.fragment(run_every=refresh_rate)(
            lambda: _render_live_content(orch, selected_ticker, show_news_filter)
        )
        live_panel()
    else:
        _render_live_content(orch, selected_ticker, show_news_filter)


if __name__ == "__main__":
    main()
