"""
Recommendation Orchestrator
=============================
Ties together: DataFeed → StatEngine → AIEngine / QuantEngine → Recommendations
Runs continuously in background; exposes thread-safe results & adaptive stats to UI.
"""

import os
import logging
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from core.data_feed import DataFeedEngine, LiveMarketState, Quote, NewsItem
from core.statistical_engine import StatisticalEngine, FullStatAnalysis
from core.ai_engine import (
    AIAnalysisEngine,
    AdaptiveTracker,
    Recommendation,
    SentimentResult,
    RiskLevel,
    compute_multilevel_risk,
    rule_based_recommendation,
)

logger = logging.getLogger("orchestrator")


@dataclass
class TickerReport:
    ticker: str
    quote: Optional[Quote]
    stat: Optional[FullStatAnalysis]
    sentiment: Optional[SentimentResult]
    risk: Optional[RiskLevel]
    recommendation: Optional[Recommendation]
    last_updated: datetime = field(default_factory=datetime.now)
    error: str = ""


class RecommendationOrchestrator:
    """
    Master controller that:
    1. Keeps DataFeedEngine running (quotes + real-time RSS/Yahoo/NewsData.io/Finnhub news)
    2. Runs StatisticalEngine on price history
    3. Evaluates prior predictions vs actual live prices (AdaptiveTracker)
    4. Runs Gemini AI synthesis (or Quantitative Engine when GEMINI_API_KEY is unset)
    5. Stores results in thread-safe dict for Streamlit UI / CLI
    """

    def __init__(self):
        self.watchlist: List[str] = [
            t.strip().upper()
            for t in os.getenv("WATCHLIST", "AAPL,MSFT,GOOGL,NVDA,TSLA").split(",")
            if t.strip()
        ]
        self.refresh_interval = int(os.getenv("REFRESH_INTERVAL", "30"))
        self.risk_profile = os.getenv("RISK_PROFILE", "moderate").strip().lower()
        self.portfolio_size = float(os.getenv("PORTFOLIO_SIZE", "10000"))

        # Engines
        self.feed_engine = DataFeedEngine(self.watchlist, self.refresh_interval)
        self.stat_engine = StatisticalEngine()
        self.ai_engine: Optional[AIAnalysisEngine] = None
        self.tracker = AdaptiveTracker()

        # State
        self.state: LiveMarketState = self.feed_engine.state
        self._reports: Dict[str, TickerReport] = {
            t: TickerReport(ticker=t, quote=None, stat=None,
                            sentiment=None, risk=None, recommendation=None)
            for t in self.watchlist
        }
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._analysis_thread: Optional[threading.Thread] = None
        self._cycle_count = 0

    def start(self):
        """Start data feed and background analysis loop."""
        try:
            self.ai_engine = AIAnalysisEngine()
            self.tracker = self.ai_engine.tracker
            logger.info("✔ AI engine initialized (Gemini Interactions API)")
        except ValueError as e:
            logger.warning(f"⚠ AI engine disabled ({e}) — running Quantitative Engine mode.")

        self.feed_engine.start()
        logger.info("✔ Data feed started")

        logger.info("⏳ Waiting for initial data …")
        for _ in range(30):
            snap = self.state.get_snapshot()
            if snap.quotes:
                break
            time.sleep(1)
        logger.info(f"✔ Got {len(self.state.get_snapshot().quotes)} quotes")

        self._stop_event.clear()
        self._analysis_thread = threading.Thread(
            target=self._analysis_loop, daemon=True, name="AnalysisLoop"
        )
        self._analysis_thread.start()
        logger.info("✔ Orchestrator fully started")

    def stop(self):
        self._stop_event.set()
        self.feed_engine.stop()
        if self._analysis_thread:
            self._analysis_thread.join(timeout=30)
        logger.info("■ Orchestrator stopped")

    def get_reports(self) -> Dict[str, TickerReport]:
        with self._lock:
            return dict(self._reports)

    def get_report(self, ticker: str) -> Optional[TickerReport]:
        with self._lock:
            return self._reports.get(ticker)

    def get_top_recommendations(self, n: int = 5,
                                actions: List[str] = None) -> List[TickerReport]:
        """Return top N recommendations sorted by confidence."""
        if actions is None:
            actions = ["STRONG BUY", "BUY", "SELL", "STRONG SELL"]
        with self._lock:
            reps = [
                r for r in self._reports.values()
                if r.recommendation and r.recommendation.action in actions
            ]
        reps.sort(key=lambda r: r.recommendation.confidence, reverse=True)
        return reps[:n]

    def get_calibration_summary(self, ticker: Optional[str] = None) -> Dict[str, float]:
        return self.tracker.get_summary(ticker)

    def get_news_provider_status(self) -> Dict[str, str]:
        nf = self.feed_engine.news_fetcher
        return {
            "newsdata": nf.newsdata_status,
            "finnhub": "active" if nf.finnhub_key else "not configured",
            "gemini": "active" if self.ai_engine else "quant-only (no key)",
        }

    # ── Analysis Loop ────────────────────────────────────────

    def _analysis_loop(self):
        """Main analysis thread – continuously updates recommendations."""
        while not self._stop_event.is_set():
            cycle_start = time.time()
            self._cycle_count += 1

            try:
                self._run_analysis_cycle()
            except Exception as e:
                logger.error(f"Analysis cycle error: {e}", exc_info=True)

            elapsed = time.time() - cycle_start
            sleep = max(0.0, 15.0 - elapsed)
            self._stop_event.wait(timeout=sleep)

    def _run_analysis_cycle(self):
        snapshot = self.state.get_snapshot()
        sp500_prices = self.state.get_sp500_prices()

        # 0. Adaptive calibration: grade prior predictions against live quotes
        if snapshot.quotes:
            self.tracker.evaluate_with_quotes(snapshot.quotes)

        # 1. Statistical analysis – parallel (CPU-bound)
        stat_results: Dict[str, FullStatAnalysis] = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = {
                ex.submit(self._compute_stats, t, sp500_prices): t
                for t in self.watchlist
            }
            for future in as_completed(futures):
                t = futures[future]
                try:
                    result = future.result(timeout=20)
                    if result:
                        stat_results[t] = result
                except Exception as e:
                    logger.debug(f"Stats failed {t}: {e}")

        # 2. Sentiment (Gemini LLM if enabled, otherwise instant NLP aggregation)
        sentiments: Dict[str, SentimentResult] = {}
        if self.ai_engine:
            with ThreadPoolExecutor(max_workers=4) as ex:
                futures = {
                    ex.submit(
                        self.ai_engine.analyze_sentiment, t, snapshot.news
                    ): t
                    for t in self.watchlist
                }
                for future in as_completed(futures):
                    t = futures[future]
                    try:
                        sentiments[t] = future.result(timeout=20)
                    except Exception as e:
                        logger.debug(f"Sentiment failed {t}: {e}")
        else:
            for t in self.watchlist:
                sentiments[t] = self._local_sentiment(t, snapshot.news)

        # 3. Multi-level Risk + Multi-step Predictions + Decision Balancing
        for ticker in self.watchlist:
            if self._stop_event.is_set():
                break

            quote = snapshot.quotes.get(ticker)
            stat = stat_results.get(ticker)
            sentiment = sentiments.get(ticker) or self._local_sentiment(ticker, snapshot.news)

            if not quote or not stat:
                if quote:
                    # Keep live quote visible even before historical finishes
                    with self._lock:
                        prev = self._reports.get(ticker)
                        if prev:
                            prev.quote = quote
                            prev.last_updated = datetime.now()
                continue

            risk = compute_multilevel_risk(
                ticker, stat, quote, snapshot.vix, self.risk_profile
            )
            rec: Optional[Recommendation] = None

            if self.ai_engine:
                try:
                    predictions = self.ai_engine.predict_multi_step(
                        ticker, stat, sentiment, quote
                    )
                    rec = self.ai_engine.generate_recommendation(
                        ticker, stat, sentiment, risk, predictions,
                        quote, self.portfolio_size, self.risk_profile
                    )
                except Exception as e:
                    logger.warning(f"AI pipeline failed {ticker}: {e}")

            if rec is None:
                cal = self.tracker.get_summary(ticker)
                rec = rule_based_recommendation(
                    ticker, stat, sentiment, risk, None, quote,
                    calibration_scale=cal["confidence_scale"],
                    reason_prefix="Quantitative Decision Engine",
                )
                if rec.predictions:
                    self.tracker.record_prediction(ticker, quote.price, rec.predictions[0])

            logger.info(
                f"  {ticker}: {rec.action} @ ${quote.price:.2f} "
                f"→ ${rec.target_price:.2f} (conf={rec.confidence:.0%}, risk={risk.name})"
            )

            report = TickerReport(
                ticker=ticker,
                quote=quote,
                stat=stat,
                sentiment=sentiment,
                risk=risk,
                recommendation=rec,
                last_updated=datetime.now(),
            )
            with self._lock:
                self._reports[ticker] = report

    def _compute_stats(self, ticker: str,
                       sp500_prices: np.ndarray) -> Optional[FullStatAnalysis]:
        """Run the full statistical pipeline for one ticker."""
        prices = self.state.get_prices(ticker)
        if len(prices) < 20:
            return None
        try:
            market = sp500_prices if len(sp500_prices) > 10 else None
            return self.stat_engine.run_full_analysis(ticker, prices, market)
        except Exception as e:
            logger.debug(f"stat_engine failed {ticker}: {e}")
            return None

    @staticmethod
    def _local_sentiment(ticker: str, news_items: List[NewsItem]) -> SentimentResult:
        """Instant local sentiment aggregation from NewsData.io / RSS / Yahoo pre-scores."""
        ticker_news = [n for n in news_items if ticker in n.tickers_mentioned]
        general_news = [n for n in news_items if not n.tickers_mentioned]
        relevant = (ticker_news[:12] + general_news[:5])[:15]
        if not relevant:
            return SentimentResult(ticker=ticker, overall_score=0.0,
                                   news_count=0, summary="No recent news found.")
        avg = float(np.mean([n.sentiment_score for n in relevant]))
        return SentimentResult(
            ticker=ticker,
            overall_score=round(avg, 3),
            news_count=len(relevant),
            key_headlines=[n.title for n in relevant[:3]],
            summary=f"Aggregated score across {len(relevant)} live articles ({avg:+.2f}).",
        )
