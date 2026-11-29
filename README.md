# 📈 Stock Intelligence Advisor

An automated, continuously running stock & news intelligence application combining real-time market feeds, rigorous statistical testing, multi-level risk analysis, adaptive prediction calibration, and Gemini AI reasoning.

## Features

- **Low-Latency Data Feed (`core/data_feed.py`)**: Concurrent live quotes (`yfinance` + optional Finnhub) and multi-source real-time financial news (NewsData.io `/api/1/market`, Yahoo Finance ticker news, Google Finance / Reuters / CNBC / MarketWatch RSS, optional Finnhub) in a bounded 24h rolling buffer.
- **Statistical Analysis Engine (`core/statistical_engine.py`)**:
  - Shapiro-Wilk / D'Agostino-Pearson **Normality Test**
  - One-Sample **Z-Test** & Rolling **Z-Score**
  - One-Sample & Two-Sample Welch **t-Test** vs S&P 500
  - **F-Test** for variance equality vs market
  - **One-Way ANOVA** across time windows (regime shift detection)
  - **Chi-Squared** serial dependence test (momentum vs mean-reversion)
  - Approximate **Dickey-Fuller Stationarity** & **OLS Regression**
  - **VaR (95%/99%)**, **CVaR**, **Sharpe**, **Sortino**, **Calmar**, **Max Drawdown**, **Beta**, **Skewness**, **Kurtosis**, and 2,000-path **Monte Carlo** price bands.
- **Adaptive AI & Decision Balancing (`core/ai_engine.py`)**:
  - Multi-step forward predictions (`1 day`, `1 week`, `1 month`) via Gemini Interactions API (`gemini-3.8-flash` / `gemini-4-argon`) with structured JSON outputs.
  - **AdaptiveTracker** grading prior predictions against live market prices to calibrate confidence.
  - **4-Level Risk Analysis** (Asset, Statistical Regime, Macro/VIX/Beta, Portfolio/Kelly sizing) and standalone quantitative fallback mode.
- **Interfaces**:
  - Streamlit auto-refreshing dashboard (`app.py`)
  - Rich headless terminal monitor (`run_monitor.py`)

## Setup

1. Copy `.env.example` to `.env` and add your keys (`.env` is gitignored and never pushed):
   ```powershell
   copy .env.example .env
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run:
   ```powershell
   # Browser dashboard
   streamlit run app.py

   # OR terminal monitor
   python run_monitor.py
   ```
4. Run unit & Streamlit UI tests:
   ```powershell
   python -m unittest tests/test_stock_advisor.py -v
   ```
