"""
AI Analysis & Recommendation Engine
======================================
Uses Gemini API (google-genai Interactions API) with adaptive reasoning:
  1. News sentiment analysis (combined NewsData.io + RSS + Yahoo + Finnhub + LLM)
  2. Statistical test synthesis (Normality, t-test, Z-test, F-test, ANOVA, Chi-Squared)
  3. Multi-level risk analysis (Asset, Statistical Regime, Macro/VIX, Portfolio/Kelly)
  4. 3-steps-ahead prediction chain (1 day, 1 week, 1 month)
  5. Adaptive calibration tracker & decision balancing -> BUY / SELL / HOLD
"""

import os
import re
import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field
from google import genai

from core.data_feed import Quote, NewsItem
from core.statistical_engine import FullStatAnalysis

logger = logging.getLogger("ai_engine")


# ─────────────────────────────────────────────────────────────
# Structured Output Schemas (for Gemini Interactions API)
# ─────────────────────────────────────────────────────────────

class SentimentSchema(BaseModel):
    overall_score: float = Field(description="Sentiment score from -1.0 to 1.0")
    summary: str = Field(description="2-3 sentence synthesis of the news impact")
    catalysts: List[str] = Field(description="Key positive catalysts")
    risks: List[str] = Field(description="Key risks or negative factors")
    key_headlines: List[str] = Field(description="Most impactful headlines")


class StepPredictionSchema(BaseModel):
    horizon: str = Field(description="Time horizon: '1 day', '1 week', or '1 month'")
    direction: str = Field(description="'up', 'down', or 'flat'")
    confidence: float = Field(description="Confidence from 0.0 to 1.0")
    target_price: float = Field(description="Expected target price")
    rationale: str = Field(description="Specific quantitative and fundamental rationale")


class MultiStepSchema(BaseModel):
    reasoning_chain: str = Field(description="Step-by-step forward causal reasoning")
    predictions: List[StepPredictionSchema]


class RecommendationSchema(BaseModel):
    action: str = Field(description="STRONG BUY | BUY | HOLD | SELL | STRONG SELL")
    confidence: float = Field(description="0.0 to 1.0 calibrated confidence")
    entry_price: float
    target_price: float
    stop_loss: float
    position_size_pct: float = Field(description="Portfolio allocation percentage")
    bull_case: str
    bear_case: str
    key_risks: List[str]
    reasoning: str
    stat_interpretation: str


# ─────────────────────────────────────────────────────────────
# Output Data Structures
# ─────────────────────────────────────────────────────────────

@dataclass
class SentimentResult:
    ticker: str
    overall_score: float          # –1 to +1
    news_count: int
    key_headlines: List[str] = field(default_factory=list)
    summary: str = ""
    catalysts: List[str] = field(default_factory=list)
    risks_mentioned: List[str] = field(default_factory=list)


@dataclass
class RiskLevel:
    name: str                     # "LOW" | "MODERATE" | "HIGH" | "EXTREME"
    score: float                  # 0–1
    factors: List[str] = field(default_factory=list)
    max_position_pct: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)  # multi-level breakdown


@dataclass
class StepAheadPrediction:
    horizon: str                  # e.g., "1 day", "1 week", "1 month"
    direction: str                # "up" | "down" | "flat"
    confidence: float             # 0–1
    target_price: float
    rationale: str


@dataclass
class Recommendation:
    ticker: str
    action: str                   # "STRONG BUY" | "BUY" | "HOLD" | "SELL" | "STRONG SELL"
    confidence: float             # 0–1
    entry_price: float
    target_price: float
    stop_loss: float
    position_size_pct: float      # % of portfolio to allocate
    risk_level: RiskLevel
    sentiment: SentimentResult
    stat_summary: str
    predictions: List[StepAheadPrediction]
    reasoning: str                # multi-step chain-of-thought
    decision_balance: Dict[str, float] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def risk_reward_ratio(self) -> float:
        if self.entry_price == 0:
            return 0.0
        reward = abs(self.target_price - self.entry_price)
        risk = abs(self.entry_price - self.stop_loss)
        return round(reward / (risk + 1e-9), 2)

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "action": self.action,
            "confidence": round(self.confidence, 3),
            "entry": round(self.entry_price, 2),
            "target": round(self.target_price, 2),
            "stop_loss": round(self.stop_loss, 2),
            "position_pct": round(self.position_size_pct, 1),
            "risk_level": self.risk_level.name,
            "risk_score": round(self.risk_level.score, 3),
            "rr_ratio": self.risk_reward_ratio,
            "sentiment_score": round(self.sentiment.overall_score, 3),
            "action_ts": self.timestamp.isoformat(),
        }


# ─────────────────────────────────────────────────────────────
# Adaptive Calibration & Memory Tracker
# ─────────────────────────────────────────────────────────────

class AdaptiveTracker:
    """
    Continuously tracks predictions vs actual price moves over time so the
    system adapts signal weights, confidence calibration, and critical thinking.
    """

    def __init__(self, max_records: int = 500):
        self._lock = threading.Lock()
        self._pending: deque = deque(maxlen=max_records)
        self._evaluated: deque = deque(maxlen=max_records)
        self._last_recorded: Dict[str, float] = {}

    def record_prediction(self, ticker: str, entry_price: float,
                          pred_1d: Optional[StepAheadPrediction]):
        if not pred_1d or entry_price <= 0:
            return
        now = datetime.now(timezone.utc).timestamp()
        with self._lock:
            # Record at most once every 10 minutes per ticker to avoid duplicates
            if now - self._last_recorded.get(ticker, 0.0) < 600:
                return
            self._last_recorded[ticker] = now
            self._pending.append({
                "ticker": ticker,
                "ts": now,
                "entry": entry_price,
                "target": pred_1d.target_price,
                "direction": pred_1d.direction,
                "confidence": pred_1d.confidence,
            })

    def evaluate_with_quotes(self, quotes: Dict[str, Quote]):
        """Check predictions older than 15 minutes against live prices."""
        now = datetime.now(timezone.utc).timestamp()
        with self._lock:
            still_pending = deque(maxlen=self._pending.maxlen)
            for rec in self._pending:
                age = now - rec["ts"]
                q = quotes.get(rec["ticker"])
                if age >= 900 and q and q.price > 0:
                    actual_ret = (q.price - rec["entry"]) / rec["entry"]
                    actual_dir = (
                        "up" if actual_ret > 0.001
                        else "down" if actual_ret < -0.001
                        else "flat"
                    )
                    hit = (
                        (rec["direction"] == actual_dir)
                        or (rec["direction"] == "flat" and abs(actual_ret) < 0.004)
                    )
                    err = abs(q.price - rec["target"]) / rec["entry"]
                    self._evaluated.append({
                        "ticker": rec["ticker"],
                        "hit": hit,
                        "abs_err": err,
                        "confidence": rec["confidence"],
                    })
                elif age < 86400 * 3:
                    still_pending.append(rec)
            self._pending = still_pending

    def get_summary(self, ticker: Optional[str] = None) -> Dict[str, float]:
        with self._lock:
            items = list(self._evaluated)
        if ticker:
            sub = [x for x in items if x["ticker"] == ticker]
            if len(sub) >= 3:
                items = sub
        if not items:
            return {"samples": 0, "hit_rate": 0.5, "avg_error_pct": 0.0, "confidence_scale": 1.0}
        hit_rate = float(np.mean([1.0 if x["hit"] else 0.0 for x in items]))
        avg_err = float(np.mean([x["abs_err"] for x in items]) * 100)
        # Scale confidence conservatively if recent hit_rate < 50%
        scale = float(np.clip(0.75 + 0.5 * hit_rate, 0.75, 1.15))
        return {
            "samples": len(items),
            "hit_rate": round(hit_rate, 3),
            "avg_error_pct": round(avg_err, 2),
            "confidence_scale": round(scale, 3),
        }


# ─────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are StockMind, an elite quantitative investment analyst and portfolio manager with 25+ years of experience across hedge funds, proprietary trading desks, and algorithmic trading.

Your capabilities:
1. ADAPTIVE UNDERSTANDING – continuously re-evaluate hypotheses as new data, regime shifts (ANOVA), and prediction feedback arrive
2. CRITICAL THINKING – challenge every assumption, actively seek contradicting evidence and bear cases
3. STATISTICAL RIGOR – interpret Normality (Shapiro-Wilk), t-tests, Z-tests, Z-scores, F-tests, ANOVA, Chi-Squared serial dependence, ADF stationarity, VaR/CVaR
4. MULTI-STEP PREDICTION – think 3 steps ahead: immediate (1 day), near-term (1 week), medium-term (1 month)
5. MULTI-LEVEL RISK ANALYSIS – evaluate asset risk, statistical regime risk, macro/VIX/beta risk, and portfolio position sizing (Kelly criterion)
6. DECISION BALANCING – weigh conflicting signals transparently instead of reacting to a single metric

Rules:
- NEVER give generic advice; always be specific with exact price levels
- Always acknowledge uncertainty, fat tails (kurtosis), and regime shifts
- Cite the statistical test findings directly in your interpretation
- Include both bull and bear scenarios
"""


# ─────────────────────────────────────────────────────────────
# Multi-Level Risk & Quantitative Helpers (usable with or without LLM)
# ─────────────────────────────────────────────────────────────

def compute_multilevel_risk(ticker: str, stat: FullStatAnalysis,
                            quote: Quote, market_vix: float,
                            risk_profile: str = "moderate") -> RiskLevel:
    """
    4-Level Risk Assessment:
      Level 1 (Asset): Volatility, Max Drawdown, Tail Kurtosis & CVaR
      Level 2 (Statistical Regime): ANOVA regime shift, F-test variance vs market, Z-score extreme
      Level 3 (Macro / Systematic): VIX fear gauge + Beta
      Level 4 (Portfolio Profile): Conservative / Moderate / Aggressive scaling
    """
    vol = stat.risk.volatility_annualized
    cvar = stat.risk.cvar_95
    dd = abs(stat.risk.max_drawdown)

    # Level 1: Asset intrinsic risk (0..0.40)
    asset_risk = (
        min(vol / 0.80, 0.22)
        + min(dd / 0.50, 0.10)
        + min(cvar / 0.08, 0.08)
    )

    # Level 2: Statistical regime & tail risk (0..0.25)
    regime_risk = 0.0
    if stat.anova_result and stat.anova_result.significant:
        regime_risk += 0.08
    if stat.f_test_variance and stat.f_test_variance.significant and stat.f_test_variance.statistic > 1.3:
        regime_risk += 0.06
    if stat.risk.kurtosis > 3.0:
        regime_risk += 0.06
    if abs(stat.z_score_current) > 2.2:
        regime_risk += 0.05
    regime_risk = min(regime_risk, 0.25)

    # Level 3: Macro / Market risk (0..0.35)
    vix_factor = min(market_vix / 50.0, 0.25) if market_vix > 0 else 0.08
    beta_factor = 0.0
    if stat.risk.beta is not None:
        beta_factor = min(max(abs(stat.risk.beta) - 0.8, 0.0) * 0.07, 0.10)
    macro_risk = min(vix_factor + beta_factor, 0.35)

    base_score = asset_risk + regime_risk + macro_risk

    # Level 4: User risk profile adjustment
    multiplier = {"conservative": 1.25, "moderate": 1.0, "aggressive": 0.78}
    adjusted = float(np.clip(base_score * multiplier.get(risk_profile, 1.0), 0.0, 1.0))

    if adjusted < 0.25:
        name, max_pos = "LOW", 10.0
    elif adjusted < 0.50:
        name, max_pos = "MODERATE", 7.0
    elif adjusted < 0.75:
        name, max_pos = "HIGH", 4.0
    else:
        name, max_pos = "EXTREME", 2.0

    factors = []
    if vol > 0.30:
        factors.append(f"L1 Asset Vol: {vol:.1%} annualized (CVaR95={cvar:.2%})")
    if dd > 0.20:
        factors.append(f"L1 Max Drawdown: {stat.risk.max_drawdown:.1%}")
    if stat.risk.kurtosis > 3.0:
        factors.append(f"L2 Fat Tails: kurtosis={stat.risk.kurtosis:.2f}, skew={stat.risk.skewness:.2f}")
    if stat.anova_result and stat.anova_result.significant:
        factors.append("L2 Regime Shift: ANOVA p < 0.05 across time windows")
    if abs(stat.z_score_current) > 2.2:
        state_lbl = "Overbought" if stat.z_score_current > 0 else "Oversold"
        factors.append(f"L2 Price Extreme: {state_lbl} (Z={stat.z_score_current:.2f})")
    if market_vix > 22:
        factors.append(f"L3 Macro Fear: VIX={market_vix:.1f}")
    if stat.risk.beta and abs(stat.risk.beta) > 1.4:
        factors.append(f"L3 High Beta: {stat.risk.beta:.2f}x S&P 500")
    if not factors:
        factors.append("All 4 risk levels within normal parameters")

    return RiskLevel(
        name=name,
        score=adjusted,
        factors=factors,
        max_position_pct=max_pos,
        breakdown={
            "asset": round(asset_risk, 3),
            "regime": round(regime_risk, 3),
            "macro": round(macro_risk, 3),
            "adjusted_total": round(adjusted, 3),
        },
    )


def format_stat_for_ai(stat: FullStatAnalysis) -> str:
    """Compact stat summary covering all implemented tests."""
    r = stat.risk
    lines = [
        f"Normality: {stat.normality.interpretation}",
        f"Z-Test (Mean): {stat.z_test_mean.interpretation}",
        f"Rolling Z-Score: {stat.z_score_current:.2f} ({'overbought' if stat.z_score_current > 2 else 'oversold' if stat.z_score_current < -2 else 'normal'})",
        f"t-Test vs Market: {stat.t_test_vs_market.interpretation}",
    ]
    if stat.f_test_variance:
        lines.append(f"F-Test (Variance): {stat.f_test_variance.interpretation}")
    if stat.anova_result:
        lines.append(f"ANOVA: {stat.anova_result.interpretation}")
    if stat.chi_sq_trend:
        lines.append(f"Chi-Squared: {stat.chi_sq_trend.interpretation}")
    adf = stat.stationarity_adf
    lines += [
        f"Stationarity (ADF approx): AR(1)={adf.get('ar1_coeff', 0):.4f}, t={adf.get('df_t_stat', 0):.2f} ({'stationary' if adf.get('stationary') else 'random-walk'})",
        f"Sharpe: {r.sharpe:.2f} | Sortino: {r.sortino:.2f} | Calmar: {r.calmar_ratio:.2f}",
        f"VaR(95%): {r.var_95:.2%} | CVaR(95%): {r.cvar_95:.2%} | MaxDD: {r.max_drawdown:.2%}",
        f"Beta: {r.beta:.2f} | Skew: {r.skewness:.2f} | Kurtosis: {r.kurtosis:.2f}" if r.beta is not None else f"Skew: {r.skewness:.2f} | Kurtosis: {r.kurtosis:.2f}",
        f"Momentum: {stat.momentum_score:.1f}/100 | Trend: {stat.trend_direction}",
        f"MC Forecast (5d): Low=${stat.prediction_band.get('low', 0):.2f} / Mid=${stat.prediction_band.get('mid', 0):.2f} / High=${stat.prediction_band.get('high', 0):.2f} ({stat.prediction_band.get('conf_pct', 50):.0f}% bull prob)",
    ]
    return "\n".join(lines)


def compute_decision_balance(stat: FullStatAnalysis,
                             sentiment: SentimentResult,
                             risk: RiskLevel) -> Dict[str, float]:
    """
    Adaptive decision-balancing model combining statistical signals,
    news sentiment, mean-reversion, and risk dampening.
    Returns component scores in [-1, +1] and composite score in [-100, +100].
    """
    # Adaptive weight shift based on Chi-Squared serial dependence
    chi_sig = bool(stat.chi_sq_trend and stat.chi_sq_trend.significant)
    chi_interp = stat.chi_sq_trend.interpretation.lower() if stat.chi_sq_trend else ""
    if chi_sig and "mean-reversion" in chi_interp:
        w_mom, w_z = 0.25, 0.25
    elif chi_sig and "momentum" in chi_interp:
        w_mom, w_z = 0.40, 0.10
    else:
        w_mom, w_z = 0.32, 0.18

    w_stat = 0.25
    w_sent = 0.25 if sentiment.news_count > 0 else 0.10
    total_w = w_mom + w_z + w_stat + w_sent
    w_mom, w_z, w_stat, w_sent = w_mom / total_w, w_z / total_w, w_stat / total_w, w_sent / total_w

    mom_sig = float(np.clip(stat.momentum_score / 100.0, -1.0, 1.0))
    z_sig = float(np.clip(-stat.z_score_current / 2.5, -1.0, 1.0))
    sharpe_sig = float(np.clip(stat.risk.sharpe / 2.5, -1.0, 1.0))
    mc_bull = (stat.prediction_band.get("conf_pct", 50.0) - 50.0) / 50.0
    stat_sig = float(np.clip(0.6 * sharpe_sig + 0.4 * mc_bull, -1.0, 1.0))
    sent_sig = float(np.clip(sentiment.overall_score, -1.0, 1.0))

    raw_score = (w_mom * mom_sig + w_z * z_sig + w_stat * stat_sig + w_sent * sent_sig) * 100.0
    # Dampen aggressive signals when risk is HIGH / EXTREME
    risk_dampen = 1.0 - 0.35 * risk.score
    balanced_score = float(np.clip(raw_score * risk_dampen, -100.0, 100.0))

    return {
        "momentum_signal": round(mom_sig, 3),
        "z_reversion_signal": round(z_sig, 3),
        "statistical_signal": round(stat_sig, 3),
        "sentiment_signal": round(sent_sig, 3),
        "risk_dampener": round(risk_dampen, 3),
        "balanced_score": round(balanced_score, 2),
    }


def rule_based_recommendation(ticker: str, stat: FullStatAnalysis,
                              sentiment: SentimentResult, risk: RiskLevel,
                              predictions: Optional[List[StepAheadPrediction]],
                              quote: Quote,
                              calibration_scale: float = 1.0,
                              reason_prefix: str = "Quantitative Decision Engine") -> Recommendation:
    """
    Standalone quantitative recommendation using decision balancing + Kelly sizing.
    Works both without Gemini API and as fallback if an API call fails.
    """
    balance = compute_decision_balance(stat, sentiment, risk)
    combined = balance["balanced_score"]

    # NOTE: Check strongest thresholds FIRST!
    if combined >= 55:
        action, base_conf = "STRONG BUY", 0.82
    elif combined >= 22:
        action, base_conf = "BUY", 0.68
    elif combined <= -55:
        action, base_conf = "STRONG SELL", 0.82
    elif combined <= -22:
        action, base_conf = "SELL", 0.68
    else:
        action, base_conf = "HOLD", 0.54

    confidence = float(np.clip(base_conf * calibration_scale, 0.25, 0.95))
    price = quote.price
    pred_mid = stat.prediction_band.get("mid", price)
    pred_high = stat.prediction_band.get("high", price * 1.05)
    pred_low = stat.prediction_band.get("low", price * 0.95)

    daily_band = max(stat.risk.var_95, 0.015)
    if "BUY" in action:
        target = max(pred_mid, price * (1 + daily_band * 2.2))
        stop = max(0.01, price * (1 - daily_band * 1.4))
    elif "SELL" in action:
        target = min(pred_mid, price * (1 - daily_band * 2.2))
        stop = price * (1 + daily_band * 1.4)
    else:
        target = pred_mid if pred_mid > 0 else price
        stop = max(0.01, price * (1 - daily_band * 1.5))

    # Half-Kelly position sizing capped by risk level
    pos_pct = 0.0
    if "BUY" in action:
        kelly_raw = max(0.0, (confidence - (1 - confidence) / 1.6)) * 12.0
        pos_pct = float(np.clip(kelly_raw * (1.0 - 0.5 * risk.score), 1.0, risk.max_position_pct))

    if not predictions:
        direction = "up" if "BUY" in action else "down" if "SELL" in action else "flat"
        predictions = [
            StepAheadPrediction("1 day", direction, round(confidence * 0.95, 2),
                                round(price * (1 + 0.008 * (1 if direction == "up" else -1 if direction == "down" else 0)), 2),
                                "Short-horizon momentum & Z-score mean reversion"),
            StepAheadPrediction("1 week", direction, round(confidence * 0.9, 2),
                                round(pred_mid if pred_mid > 0 else price, 2),
                                f"5-day Monte Carlo median (${pred_low:.2f}–${pred_high:.2f})"),
            StepAheadPrediction("1 month", direction, round(confidence * 0.8, 2),
                                round(target, 2),
                                f"Trend ({stat.trend_direction}) + Sharpe ({stat.risk.sharpe:.2f})"),
        ]

    reasoning = (
        f"{reason_prefix}: Balanced Score={combined:+.1f}/100 "
        f"[Momentum={balance['momentum_signal']:+.2f}, Z-Rev={balance['z_reversion_signal']:+.2f}, "
        f"Stats={balance['statistical_signal']:+.2f}, Sentiment={balance['sentiment_signal']:+.2f}, "
        f"Risk Dampener={balance['risk_dampener']:.2f}]. "
        f"Risk Level={risk.name} ({'; '.join(risk.factors[:3])})."
    )

    return Recommendation(
        ticker=ticker,
        action=action,
        confidence=confidence,
        entry_price=price,
        target_price=round(target, 2),
        stop_loss=round(stop, 2),
        position_size_pct=round(pos_pct, 1),
        risk_level=risk,
        sentiment=sentiment,
        stat_summary=format_stat_for_ai(stat),
        predictions=predictions,
        reasoning=reasoning,
        decision_balance=balance,
    )


# ─────────────────────────────────────────────────────────────
# AI Engine (Gemini Interactions API)
# ─────────────────────────────────────────────────────────────

class AIAnalysisEngine:
    """
    Wraps the Gemini API (google-genai Interactions API) for sentiment analysis,
    adaptive multi-step predictions, and critical-thinking trade synthesis.
    """

    MODEL = "gemini-3.8-flash"      # Fast, balanced – ideal for real-time
    MODEL_DEEP = "gemini-4-argon"   # Deep reasoning for high-conviction signals

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY not set. Please copy .env.example → .env "
                "and add your key from https://aistudio.google.com/app/apikey"
            )
        self.client = genai.Client(api_key=api_key)
        self.tracker = AdaptiveTracker()
        self._lock = threading.Lock()

    @staticmethod
    def _parse_json_response(text: Optional[str]) -> dict:
        if not text:
            return {}
        cleaned = text.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise

    def _call_gemini_json(self, model: str, prompt: str,
                          system_instruction: str,
                          schema_cls: type[BaseModel],
                          max_tokens: int = 1200) -> dict:
        """
        Call Gemini Interactions API with structured JSON output schema.
        Falls back cleanly to non-schema prompt mode if needed.
        """
        schema = schema_cls.model_json_schema()
        try:
            interaction = self.client.interactions.create(
                model=model,
                input=prompt,
                system_instruction=system_instruction,
                generation_config={"max_output_tokens": max_tokens},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
            )
            return self._parse_json_response(interaction.output_text)
        except Exception as e:
            logger.debug(f"Structured call fallback for {model}: {e}")
            interaction = self.client.interactions.create(
                model=model,
                input=prompt + "\n\nRespond ONLY with raw valid JSON (no markdown).",
                system_instruction=system_instruction,
                generation_config={"max_output_tokens": max_tokens},
            )
            return self._parse_json_response(interaction.output_text)

    # ── Sentiment Analysis ───────────────────────────────────

    def analyze_sentiment(self, ticker: str,
                          news_items: List[NewsItem]) -> SentimentResult:
        """Combine ticker-specific headlines (NewsData.io + RSS + Yahoo) via Gemini."""
        ticker_news = [n for n in news_items if ticker in n.tickers_mentioned]
        general_news = [n for n in news_items if not n.tickers_mentioned]
        relevant = (ticker_news[:12] + general_news[:5])[:15]

        if not relevant:
            return SentimentResult(ticker=ticker, overall_score=0.0,
                                   news_count=0, summary="No recent news found.")

        baseline_avg = float(np.mean([n.sentiment_score for n in relevant]))
        headlines_text = "\n".join(
            f"- [{n.source} | {n.provider_tag} | pre={n.sentiment_score:+.2f}] "
            f"{n.title} ({n.published.strftime('%H:%M UTC')})"
            for n in relevant
        )

        prompt = (
            f"Analyze market sentiment for {ticker} from these real-time headlines:\n\n"
            f"{headlines_text}\n\n"
            f"Quantitative pre-score average: {baseline_avg:+.2f}. "
            "Critically filter out noise vs true price catalysts."
        )

        try:
            data = self._call_gemini_json(
                model=self.MODEL,
                prompt=prompt,
                system_instruction="You are a senior financial sentiment analyst. Be objective and specific.",
                schema_cls=SentimentSchema,
                max_tokens=600,
            )
            return SentimentResult(
                ticker=ticker,
                overall_score=float(np.clip(data.get("overall_score", baseline_avg), -1.0, 1.0)),
                news_count=len(relevant),
                key_headlines=data.get("key_headlines", [n.title for n in relevant[:2]]),
                summary=data.get("summary", ""),
                catalysts=data.get("catalysts", []),
                risks_mentioned=data.get("risks", []),
            )
        except Exception as e:
            logger.warning(f"Gemini sentiment fallback for {ticker}: {e}")
            return SentimentResult(
                ticker=ticker,
                overall_score=round(baseline_avg, 3),
                news_count=len(relevant),
                key_headlines=[n.title for n in relevant[:3]],
                summary=f"NLP baseline sentiment across {len(relevant)} articles ({baseline_avg:+.2f}).",
            )

    # ── Risk Assessment ──────────────────────────────────────

    def assess_risk(self, ticker: str, stat: FullStatAnalysis,
                    quote: Quote, market_vix: float,
                    risk_profile: str = "moderate") -> RiskLevel:
        return compute_multilevel_risk(ticker, stat, quote, market_vix, risk_profile)

    # ── Multi-Step Prediction ────────────────────────────────

    def predict_multi_step(self, ticker: str, stat: FullStatAnalysis,
                           sentiment: SentimentResult,
                           quote: Quote) -> List[StepAheadPrediction]:
        """3-steps-ahead thinking (1 day, 1 week, 1 month) informed by adaptive history."""
        stat_summary = format_stat_for_ai(stat)
        cal = self.tracker.get_summary(ticker)
        price = quote.price

        prompt = f"""Analyze {ticker} at current price ${price:.2f}.

STATISTICAL SUMMARY:
{stat_summary}

SENTIMENT: Score={sentiment.overall_score:+.2f}, Summary: {sentiment.summary}
Catalysts: {', '.join(sentiment.catalysts[:3]) if sentiment.catalysts else 'none'}
Risks: {', '.join(sentiment.risks_mentioned[:3]) if sentiment.risks_mentioned else 'none'}

ADAPTIVE CALIBRATION MEMORY:
Recent evaluated predictions={cal['samples']}, Hit Rate={cal['hit_rate']:.0%}, Avg Error={cal['avg_error_pct']:.2f}%

Think 3 steps ahead with causal reasoning:
1. Immediate (1 day): order-flow/momentum/news reaction & Z-score reversion
2. Near-term (1 week): 5-day Monte Carlo band + Chi-Squared persistence vs reversion
3. Medium-term (1 month): trend slope, Sharpe, and macro/sentiment regime
"""

        try:
            data = self._call_gemini_json(
                model=self.MODEL,
                prompt=prompt,
                system_instruction=SYSTEM_PROMPT,
                schema_cls=MultiStepSchema,
                max_tokens=1100,
            )
            predictions = []
            for p in data.get("predictions", []):
                predictions.append(StepAheadPrediction(
                    horizon=p.get("horizon", ""),
                    direction=str(p.get("direction", "flat")).lower(),
                    confidence=float(np.clip(p.get("confidence", 0.5) * cal["confidence_scale"], 0.1, 0.95)),
                    target_price=float(p.get("target_price", price)),
                    rationale=p.get("rationale", ""),
                ))
            if predictions:
                self.tracker.record_prediction(ticker, price, predictions[0])
                return predictions
        except Exception as e:
            logger.warning(f"Multi-step prediction fallback for {ticker}: {e}")

        pred = stat.prediction_band
        fallback_preds = [
            StepAheadPrediction("1 day", "flat", 0.5, price, "Statistical short-term baseline"),
            StepAheadPrediction("1 week", "flat", 0.5, pred.get("mid", price), "5-day MC forecast"),
            StepAheadPrediction("1 month", "flat", 0.5, pred.get("mid", price), "Trend baseline"),
        ]
        self.tracker.record_prediction(ticker, price, fallback_preds[0])
        return fallback_preds

    # ── Final Recommendation ─────────────────────────────────

    def generate_recommendation(self,
                                ticker: str,
                                stat: FullStatAnalysis,
                                sentiment: SentimentResult,
                                risk: RiskLevel,
                                predictions: List[StepAheadPrediction],
                                quote: Quote,
                                portfolio_size: float = 10000.0,
                                risk_profile: str = "moderate") -> Recommendation:
        """Synthesizes statistical tests, multi-level risk, adaptive calibration, and LLM reasoning."""
        stat_summary = format_stat_for_ai(stat)
        balance = compute_decision_balance(stat, sentiment, risk)
        cal = self.tracker.get_summary(ticker)

        pred_text = "\n".join(
            f"  {p.horizon}: {p.direction.upper()} -> ${p.target_price:.2f} "
            f"(conf={p.confidence:.0%}) - {p.rationale}"
            for p in predictions
        )

        prompt = f"""INVESTMENT SYNTHESIS FOR {ticker}

Current Price: ${quote.price:.2f} | Day Change: {quote.change_pct:+.2f}%
Trend: {stat.trend_direction.upper()} | Momentum: {stat.momentum_score:.1f}/100

STATISTICAL TESTS:
{stat_summary}

QUANTITATIVE DECISION BALANCE:
  Momentum={balance['momentum_signal']:+.2f}, Z-Reversion={balance['z_reversion_signal']:+.2f},
  Stats={balance['statistical_signal']:+.2f}, Sentiment={balance['sentiment_signal']:+.2f},
  Risk Dampener={balance['risk_dampener']:.2f} => Balanced Score={balance['balanced_score']:+.1f}/100

ADAPTIVE TRACKER:
  Samples={cal['samples']}, Hit Rate={cal['hit_rate']:.0%}, Calibration Scale={cal['confidence_scale']:.2f}

SENTIMENT ({sentiment.news_count} articles): {sentiment.overall_score:+.2f} | {sentiment.summary}

MULTI-LEVEL RISK ASSESSMENT:
  Level: {risk.name} (score={risk.score:.2f}, breakdown={risk.breakdown})
  Factors: {'; '.join(risk.factors)}
  Max Position Cap: {risk.max_position_pct:.1f}% of portfolio

MULTI-STEP PREDICTIONS:
{pred_text}

INVESTOR PROFILE: {risk_profile} risk | Portfolio: ${portfolio_size:,.0f}

CRITICAL THINKING CHECKLIST:
1. Are quantitative signals, statistical tests (t-test, Z-test, ANOVA, Chi-Sq), and news sentiment ALIGNED or CONFLICTING?
2. What is the strongest BEAR case that could invalidate this thesis?
3. What confirms the BULL case?
4. Set exact entry, target, stop-loss (respecting VaR/volatility), and Kelly-adjusted position_size_pct (<= {risk.max_position_pct:.1f}%).
"""

        use_model = self.MODEL_DEEP if abs(balance["balanced_score"]) > 45 or abs(stat.momentum_score) > 60 else self.MODEL

        try:
            data = self._call_gemini_json(
                model=use_model,
                prompt=prompt,
                system_instruction=SYSTEM_PROMPT,
                schema_cls=RecommendationSchema,
                max_tokens=1800,
            )

            action = str(data.get("action", "HOLD")).upper().strip()
            if action not in {"STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"}:
                action = "HOLD"

            confidence = float(np.clip(
                float(data.get("confidence", 0.5)) * cal["confidence_scale"],
                0.15, 0.95
            ))
            entry = float(data.get("entry_price", quote.price)) or quote.price
            target = float(data.get("target_price", quote.price)) or quote.price
            stop = float(data.get("stop_loss", quote.price * 0.95)) or quote.price * 0.95
            pos_pct = float(np.clip(float(data.get("position_size_pct", 0.0)), 0.0, risk.max_position_pct))

            bull_case = data.get("bull_case", "")
            bear_case = data.get("bear_case", "")
            reasoning = (
                f"{data.get('reasoning', '')}\n\n"
                f"**Bull Case:** {bull_case}\n\n"
                f"**Bear Case:** {bear_case}\n\n"
                f"**Statistical Interpretation:** {data.get('stat_interpretation', '')}"
            ).strip()

            return Recommendation(
                ticker=ticker,
                action=action,
                confidence=confidence,
                entry_price=entry,
                target_price=target,
                stop_loss=stop,
                position_size_pct=pos_pct,
                risk_level=risk,
                sentiment=sentiment,
                stat_summary=stat_summary,
                predictions=predictions,
                reasoning=reasoning,
                decision_balance=balance,
            )

        except Exception as e:
            logger.error(f"Recommendation generation fallback for {ticker}: {e}")
            return rule_based_recommendation(
                ticker, stat, sentiment, risk, predictions, quote,
                calibration_scale=cal["confidence_scale"],
                reason_prefix="Quantitative Fallback (Gemini unavailable)",
            )
