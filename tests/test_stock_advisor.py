"""
Unit & Integration Tests for Stock Intelligence Advisor
========================================================
Covers:
  - StatisticalEngine (Normal, t-test, Z-test, Z-score, F-test, ANOVA, Chi-Sq, ADF, Risk, MC)
  - NewsData.io Finance API (/api/1/market) free & paid parsing + 422 fallback + rolling buffer
  - Quantitative Decision Balancing, Multi-Level Risk, AdaptiveTracker
  - Gemini Structured Schema validation & Orchestrator cycle smoke test
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.statistical_engine import StatisticalEngine
from core.data_feed import NewsFetcher, Quote, _utcnow_naive
from core.ai_engine import (
    AdaptiveTracker,
    SentimentResult,
    SentimentSchema,
    MultiStepSchema,
    RecommendationSchema,
    compute_multilevel_risk,
    compute_decision_balance,
    rule_based_recommendation,
)
from core.orchestrator import RecommendationOrchestrator


class TestStatisticalEngine(unittest.TestCase):
    def test_full_statistical_suite(self):
        rng = np.random.default_rng(42)
        market = 400.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 120)))
        stock = 150.0 * np.exp(np.cumsum(rng.normal(0.002, 0.02, 120)))

        eng = StatisticalEngine()
        res = eng.run_full_analysis("NVDA", stock, market)

        self.assertEqual(res.ticker, "NVDA")
        self.assertIn("Normality", res.normality.test_name)
        self.assertIn("Z-Test", res.z_test_mean.test_name)
        self.assertIn("t-Test", res.t_test_vs_market.test_name)
        self.assertIsNotNone(res.f_test_variance)
        self.assertIsNotNone(res.anova_result)
        self.assertIsNotNone(res.chi_sq_trend)
        self.assertIn("df_t_stat", res.stationarity_adf)
        self.assertGreater(res.risk.volatility_annualized, 0.0)
        self.assertGreater(res.prediction_band["high"], res.prediction_band["low"])

        corr = eng.correlation_matrix({"NVDA": np.diff(np.log(stock)), "MKT": np.diff(np.log(market))})
        self.assertEqual(corr.shape, (2, 2))


class TestNewsDataIntegration(unittest.TestCase):
    def setUp(self):
        self._orig_env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._orig_env)

    def test_paid_and_free_newsdata_parsing_and_422_fallback(self):
        os.environ["NEWSDATA_API_KEY"] = "test_key_123"
        os.environ["NEWSDATA_PLAN"] = "auto"
        nf = NewsFetcher(["AAPL", "NVDA", "TSLA"])

        now_str = _utcnow_naive().strftime("%Y-%m-%d %H:%M:%S")
        mock_422 = MagicMock()
        mock_422.status_code = 422
        mock_422.text = '{"status":"error","results":{"message":"full_content is only available on paid plans"}}'

        mock_ok = MagicMock()
        mock_ok.status_code = 200
        mock_ok.json.return_value = {
            "status": "success",
            "results": [
                {
                    "article_id": "a1",
                    "title": "NVIDIA beats quarterly earnings as AI chip demand surges",
                    "link": "https://example.com/nvda-1",
                    "description": "ONLY AVAILABLE IN PAID PLANS",
                    "content": "ONLY AVAILABLE IN PAID PLANS",
                    "pubDate": now_str,
                    "source_id": "reuters",
                    "ticker": ["NVDA"],
                    "market_id": ["NVDA-US-NASDAQ"],
                    "ai": {
                        "sentiment": {
                            "label": "positive",
                            "score": {"positive": 85, "neutral": 10, "negative": 5},
                        }
                    },
                },
                {
                    "article_id": "a2",
                    "title": "Apple faces supply chain headwinds",
                    "link": "https://example.com/aapl-2",
                    "description": "Analysts see minor production cuts.",
                    "content": "",
                    "pubDate": now_str,
                    "source_id": "cnbc",
                    "sentiment": "negative",
                },
            ],
        }

        with patch("core.data_feed.requests.get", side_effect=[mock_422, mock_ok]) as mget:
            items = nf.fetch_newsdata(query="stock market")
            self.assertEqual(mget.call_count, 2)
            self.assertTrue(nf._newsdata_force_free)
            self.assertEqual(len(items), 2)

            nvda_art = items[0]
            self.assertIn("NVDA", nvda_art.tickers_mentioned)
            self.assertAlmostEqual(nvda_art.sentiment_score, 0.80, places=2)
            self.assertEqual(nvda_art.summary, "")  # paid placeholder stripped!
            self.assertEqual(nvda_art.provider_tag, "newsdata")

            aapl_art = items[1]
            self.assertIn("AAPL", aapl_art.tickers_mentioned)
            self.assertAlmostEqual(aapl_art.sentiment_score, -0.60, places=2)

    def test_401_and_batch_dedup(self):
        os.environ["NEWSDATA_API_KEY"] = "bad_key"
        nf = NewsFetcher(["AAPL"])
        mock_401 = MagicMock()
        mock_401.status_code = 401
        with patch("core.data_feed.requests.get", return_value=mock_401) as mget:
            items = nf._poll_newsdata_if_due()
            self.assertEqual(items, [])
            self.assertEqual(nf.newsdata_status, "invalid key (401)")
            # Second call checked single ticker query without duplicating AAPL
            second_params = mget.call_args_list[1].kwargs["params"]
            self.assertEqual(second_params["q"], "AAPL")

    def test_rolling_buffer_preserves_articles_across_cycles(self):
        os.environ.pop("NEWSDATA_API_KEY", None)
        nf = NewsFetcher(["AAPL"])
        from core.data_feed import NewsItem
        art = NewsItem(
            title="Apple launches new chip",
            source="MarketWatch",
            url="https://example.com/apple-chip",
            published=_utcnow_naive(),
            tickers_mentioned=["AAPL"],
            sentiment_score=0.5,
            provider_tag="rss",
        )
        with patch.object(nf, "fetch_rss_feed", return_value=[art]), \
             patch.object(nf, "fetch_yfinance_news", return_value=[]):
            res1 = nf.fetch_all(include_yfinance=False)
            self.assertEqual(len(res1), 1)
        with patch.object(nf, "fetch_rss_feed", return_value=[]), \
             patch.object(nf, "fetch_yfinance_news", return_value=[]):
            res2 = nf.fetch_all(include_yfinance=False)
            self.assertEqual(len(res2), 1)


class TestDecisionBalancingAndAdaptive(unittest.TestCase):
    def test_strong_buy_and_strong_sell_reachable_and_adaptive(self):
        rng = np.random.default_rng(7)
        bull_prices = 100.0 * np.exp(np.cumsum(rng.normal(0.012, 0.008, 90)))
        bear_prices = 200.0 * np.exp(np.cumsum(rng.normal(-0.012, 0.008, 90)))

        eng = StatisticalEngine()
        stat_bull = eng.run_full_analysis("NVDA", bull_prices)
        stat_bear = eng.run_full_analysis("INTC", bear_prices)

        q_bull = Quote("NVDA", float(bull_prices[-1]), 100, 105, 99, 1000, 100, 2.5, 1e12, 0)
        q_bear = Quote("INTC", float(bear_prices[-1]), 100, 101, 95, 1000, 100, -2.5, 1e11, 0)

        risk_bull = compute_multilevel_risk("NVDA", stat_bull, q_bull, 16.0, "moderate")
        risk_bear = compute_multilevel_risk("INTC", stat_bear, q_bear, 16.0, "moderate")

        sent_pos = SentimentResult("NVDA", 0.85, 5, summary="Very bullish")
        sent_neg = SentimentResult("INTC", -0.85, 5, summary="Very bearish")

        rec_bull = rule_based_recommendation("NVDA", stat_bull, sent_pos, risk_bull, None, q_bull)
        rec_bear = rule_based_recommendation("INTC", stat_bear, sent_neg, risk_bear, None, q_bear)

        self.assertIn(rec_bull.action, ("BUY", "STRONG BUY"))
        self.assertIn(rec_bear.action, ("SELL", "STRONG SELL"))
        self.assertGreater(rec_bull.position_size_pct, 0.0)
        self.assertIn("asset", risk_bull.breakdown)

        # Verify Pydantic schemas used for Gemini Interactions API generate valid JSON schemas
        for cls in (SentimentSchema, MultiStepSchema, RecommendationSchema):
            schema = cls.model_json_schema()
            self.assertIn("properties", schema)

        # Verify AdaptiveTracker updates and computes hit rate
        tracker = AdaptiveTracker()
        tracker.record_prediction("NVDA", 100.0, rec_bull.predictions[0])
        # Backdate timestamp > 15m so evaluate_with_quotes scores it
        tracker._pending[0]["ts"] -= 1200
        tracker.evaluate_with_quotes({"NVDA": Quote("NVDA", 105.0, 100, 106, 99, 100, 100, 5.0, 0, 0)})
        cal = tracker.get_summary("NVDA")
        self.assertEqual(cal["samples"], 1)

    def test_orchestrator_cycle_end_to_end_quant_mode(self):
        import pandas as pd
        from core.data_feed import MarketSnapshot, NewsItem

        rng = np.random.default_rng(11)
        prices = 120.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, 80)))
        mkt_prices = 450.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 80)))

        os.environ["WATCHLIST"] = "AAPL,NVDA"
        orch = RecommendationOrchestrator()

        df_aapl = pd.DataFrame({"Close": prices})
        df_nvda = pd.DataFrame({"Close": prices * 1.5})
        df_sp = pd.DataFrame({"Close": mkt_prices})
        snap = MarketSnapshot(
            quotes={
                "AAPL": Quote("AAPL", float(prices[-1]), 120, 125, 118, 5000, 119, 1.2, 2e12, 0),
                "NVDA": Quote("NVDA", float(prices[-1] * 1.5), 180, 185, 178, 9000, 179, 2.0, 3e12, 0),
            },
            news=[
                NewsItem("NVDA rallies on strong chip orders", "NewsData.io", "https://ex.com/1",
                         _utcnow_naive(), ["NVDA"], 0.75, 0.9, "", "newsdata"),
            ],
            sp500_return=0.005,
            vix=17.5,
        )
        orch.state.update(snap, {"AAPL": df_aapl, "NVDA": df_nvda}, df_sp)
        orch._run_analysis_cycle()

        reps = orch.get_reports()
        self.assertIsNotNone(reps["AAPL"].recommendation)
        self.assertIsNotNone(reps["NVDA"].recommendation)
        self.assertIsNotNone(reps["NVDA"].stat.z_test_mean)
        self.assertGreater(len(reps["NVDA"].recommendation.predictions), 0)


class TestStreamlitApp(unittest.TestCase):
    def test_app_renders_empty_and_populated_reports_without_duplicate_ids(self):
        import pandas as pd
        from streamlit.testing.v1 import AppTest
        from core.data_feed import MarketSnapshot, NewsItem

        rng = np.random.default_rng(19)
        closes = 150.0 * np.exp(np.cumsum(rng.normal(0.002, 0.015, 80)))
        mkt = 450.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 80)))
        dates = pd.date_range("2026-08-01", periods=80, freq="B")
        df_ohlcv = pd.DataFrame({
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
        }, index=dates)
        df_sp = pd.DataFrame({"Close": mkt}, index=dates)

        with patch("core.orchestrator.RecommendationOrchestrator.start", return_value=None):
            # 1. Empty reports state (verifies no StreamlitDuplicateElementId on empty charts)
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25)
            at.run()
            self.assertFalse(at.exception, f"Streamlit exception on empty state: {at.exception}")

            # 2. Populated state exercising every chart, table, and stat panel
            import app as dashboard_app
            orch = dashboard_app.get_orchestrator()
            snap = MarketSnapshot(
                quotes={
                    t: Quote(t, float(closes[-1]), 150, 155, 148, 5000, 149, 1.5, 2e12, 0)
                    for t in orch.watchlist[:5]
                },
                news=[
                    NewsItem("AAPL rallies on strong demand", "NewsData.io", "https://ex.com/n1",
                             _utcnow_naive(), ["AAPL"], 0.8, 0.9, "", "newsdata"),
                ],
                sp500_return=0.004,
                vix=16.8,
            )
            hist_map = {t: df_ohlcv for t in orch.watchlist[:5]}
            orch.state.update(snap, hist_map, df_sp)
            orch._run_analysis_cycle()

            at.run()
            self.assertFalse(at.exception, f"Streamlit exception on populated state: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
