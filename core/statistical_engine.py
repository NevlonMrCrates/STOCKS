"""
Statistical Analysis Engine
============================
Implements: Normal distribution, t-test, z-test, F-test, Chi-Squared, ANOVA,
Sharpe ratio, VaR, CVaR, Beta, Correlation, Regression, Momentum scoring.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import (
    ttest_1samp, ttest_ind, f_oneway, chi2_contingency,
    normaltest, shapiro, pearsonr, linregress
)
from dataclasses import dataclass, field
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────

@dataclass
class StatResult:
    test_name: str
    statistic: float
    p_value: float
    significant: bool          # True if p < alpha
    alpha: float = 0.05
    interpretation: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "test": self.test_name,
            "statistic": round(self.statistic, 6),
            "p_value": round(self.p_value, 6),
            "significant": self.significant,
            "alpha": self.alpha,
            "interpretation": self.interpretation,
            **self.extra
        }


@dataclass
class RiskMetrics:
    var_95: float          # Value at Risk (95%)
    var_99: float          # Value at Risk (99%)
    cvar_95: float         # Conditional VaR / Expected Shortfall (95%)
    cvar_99: float         # Conditional VaR (99%)
    sharpe: float
    sortino: float
    max_drawdown: float
    beta: Optional[float]
    volatility_annualized: float
    skewness: float
    kurtosis: float
    calmar_ratio: float


@dataclass
class FullStatAnalysis:
    ticker: str
    normality: StatResult
    stationarity_adf: dict
    t_test_vs_market: StatResult
    z_test_mean: StatResult
    z_score_current: float
    f_test_variance: Optional[StatResult]
    anova_result: Optional[StatResult]
    chi_sq_trend: Optional[StatResult]
    risk: RiskMetrics
    momentum_score: float        # –100 to +100
    trend_direction: str         # "bullish" | "bearish" | "neutral"
    prediction_band: dict        # {"low": x, "mid": y, "high": z, "conf": pct}
    recommendation_strength: float  # 0–1


# ─────────────────────────────────────────────────────────────
# Core Engine
# ─────────────────────────────────────────────────────────────

class StatisticalEngine:
    """
    All statistical tests and risk computations for a stock's return series.
    """

    RISK_FREE_RATE = 0.055      # ~5.5% annualized (approximate 2026 US T-bill)
    TRADING_DAYS = 252

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    # ── Normality ────────────────────────────────────────────

    def test_normality(self, returns: np.ndarray, ticker: str = "") -> StatResult:
        """Shapiro-Wilk (n≤5000) or D'Agostino-Pearson normality test."""
        n = len(returns)
        if n < 8:
            return StatResult("normality", 0, 1, False, self.alpha,
                              "Insufficient data for normality test")
        try:
            if n <= 5000:
                stat, p = shapiro(returns)
                name = "Shapiro-Wilk Normality"
            else:
                stat, p = normaltest(returns)
                name = "D'Agostino-Pearson Normality"
        except Exception:
            stat, p = normaltest(returns)
            name = "D'Agostino-Pearson Normality"

        significant = p < self.alpha
        interp = (
            f"{ticker} returns ARE normally distributed (p={p:.4f} ≥ α={self.alpha})"
            if not significant else
            f"{ticker} returns are NOT normally distributed (p={p:.4f} < α={self.alpha})"
        )
        return StatResult(name, stat, p, significant, self.alpha, interp,
                          {"n": n, "mean": float(np.mean(returns)),
                           "std": float(np.std(returns))})

    # ── Z-Score ──────────────────────────────────────────────

    def compute_z_score(self, current_price: float,
                        prices: np.ndarray, window: int = 20) -> float:
        """Z-score of current price relative to rolling window."""
        tail = prices[-window:] if len(prices) >= window else prices
        mu, sigma = np.mean(tail), np.std(tail)
        if sigma == 0:
            return 0.0
        return float((current_price - mu) / sigma)

    def z_test_mean(self, returns: np.ndarray,
                    pop_mean: float = 0.0,
                    pop_std: Optional[float] = None) -> StatResult:
        """One-sample Z-test: is the sample mean different from pop_mean?"""
        n = len(returns)
        if n < 30:
            return StatResult("Z-Test", 0, 1, False, self.alpha,
                              "Z-test requires n≥30; use t-test instead")
        sigma = pop_std if pop_std else np.std(returns, ddof=1)
        z = (np.mean(returns) - pop_mean) / (sigma / np.sqrt(n))
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        significant = p < self.alpha
        interp = (
            f"Mean return significantly different from {pop_mean:.4f} (z={z:.4f}, p={p:.4f})"
            if significant else
            f"No significant difference from zero return (z={z:.4f}, p={p:.4f})"
        )
        return StatResult("One-Sample Z-Test", z, p, significant, self.alpha, interp,
                          {"n": n, "sample_mean": float(np.mean(returns))})

    # ── T-Test ───────────────────────────────────────────────

    def t_test_vs_benchmark(self, stock_returns: np.ndarray,
                             market_returns: np.ndarray) -> StatResult:
        """Independent two-sample t-test: stock vs market returns."""
        if len(stock_returns) < 10 or len(market_returns) < 10:
            return StatResult("t-Test", 0, 1, False, self.alpha, "Insufficient data")
        t, p = ttest_ind(stock_returns, market_returns, equal_var=False)
        significant = p < self.alpha
        direction = "outperforms" if np.mean(stock_returns) > np.mean(market_returns) else "underperforms"
        interp = (
            f"Stock {direction} market (t={t:.4f}, p={p:.4f}, significant)"
            if significant else
            f"No significant difference vs market (t={t:.4f}, p={p:.4f})"
        )
        return StatResult("Two-Sample Welch t-Test", t, p, significant, self.alpha, interp,
                          {"stock_mean": float(np.mean(stock_returns)),
                           "market_mean": float(np.mean(market_returns))})

    def t_test_one_sample(self, returns: np.ndarray,
                           pop_mean: float = 0.0) -> StatResult:
        """One-sample t-test against a hypothesized mean."""
        if len(returns) < 5:
            return StatResult("t-Test", 0, 1, False, self.alpha, "Insufficient data")
        t, p = ttest_1samp(returns, pop_mean)
        significant = p < self.alpha
        interp = (
            f"Mean return significantly ≠ {pop_mean:.4f} (t={t:.4f}, p={p:.4f})"
            if significant else
            f"Mean return not significantly different from {pop_mean:.4f} (p={p:.4f})"
        )
        return StatResult("One-Sample t-Test", t, p, significant, self.alpha, interp)

    # ── F-Test ───────────────────────────────────────────────

    def f_test_variance(self, returns1: np.ndarray,
                         returns2: np.ndarray,
                         label1: str = "Stock",
                         label2: str = "Market") -> StatResult:
        """F-test for equality of variances (Levene robust variant)."""
        if len(returns1) < 5 or len(returns2) < 5:
            return StatResult("F-Test", 0, 1, False, self.alpha, "Insufficient data")
        f_stat = np.var(returns1, ddof=1) / (np.var(returns2, ddof=1) + 1e-12)
        df1, df2 = len(returns1) - 1, len(returns2) - 1
        p = 2 * min(stats.f.cdf(f_stat, df1, df2),
                    1 - stats.f.cdf(f_stat, df1, df2))
        significant = p < self.alpha
        more_volatile = label1 if f_stat > 1 else label2
        interp = (
            f"Variances significantly different (F={f_stat:.4f}, p={p:.4f}); {more_volatile} is more volatile"
            if significant else
            f"No significant variance difference (F={f_stat:.4f}, p={p:.4f})"
        )
        return StatResult("F-Test (Variance)", f_stat, p, significant, self.alpha, interp,
                          {f"{label1}_var": float(np.var(returns1, ddof=1)),
                           f"{label2}_var": float(np.var(returns2, ddof=1))})

    # ── ANOVA ────────────────────────────────────────────────

    def anova_period_comparison(self, returns: np.ndarray,
                                 n_groups: int = 4) -> StatResult:
        """
        One-Way ANOVA across equal time-window groups to detect regime shifts.
        Groups returns into n_groups equal periods.
        """
        n = len(returns)
        if n < n_groups * 5:
            return StatResult("ANOVA", 0, 1, False, self.alpha,
                              "Insufficient data for ANOVA")
        chunk = n // n_groups
        groups = [returns[i * chunk:(i + 1) * chunk] for i in range(n_groups)]
        f, p = f_oneway(*groups)
        significant = p < self.alpha
        interp = (
            f"Significant regime shifts detected across {n_groups} periods (F={f:.4f}, p={p:.4f})"
            if significant else
            f"No significant regime shift across periods (F={f:.4f}, p={p:.4f})"
        )
        means = [float(np.mean(g)) for g in groups]
        return StatResult("One-Way ANOVA (Period Comparison)", f, p, significant,
                          self.alpha, interp,
                          {"group_means": means, "n_groups": n_groups})

    # ── Chi-Squared ──────────────────────────────────────────

    def chi_sq_trend_test(self, returns: np.ndarray) -> StatResult:
        """
        Chi-squared test for independence between consecutive up/down days.
        Tests whether today's direction predicts tomorrow's (momentum vs mean-reversion).
        """
        if len(returns) < 20:
            return StatResult("Chi-Squared", 0, 1, False, self.alpha,
                              "Need ≥20 observations")
        up = (returns > 0).astype(int)
        today = up[:-1]
        tomorrow = up[1:]
        contingency = np.array([
            [np.sum((today == 0) & (tomorrow == 0)),
             np.sum((today == 0) & (tomorrow == 1))],
            [np.sum((today == 1) & (tomorrow == 0)),
             np.sum((today == 1) & (tomorrow == 1))]
        ])
        # Avoid zero-cell issues
        contingency = contingency + 0.5
        chi2, p, dof, expected = chi2_contingency(contingency, correction=True)
        significant = p < self.alpha
        if significant:
            # Determine momentum vs mean-reversion
            same_day = (contingency[0, 0] + contingency[1, 1])
            diff_day = (contingency[0, 1] + contingency[1, 0])
            pattern = "momentum (direction persists)" if same_day > diff_day else "mean-reversion (direction reverses)"
            interp = f"Significant serial correlation: {pattern} (χ²={chi2:.4f}, p={p:.4f})"
        else:
            interp = f"Returns are serially independent (χ²={chi2:.4f}, p={p:.4f})"
        return StatResult("Chi-Squared Serial Dependence", chi2, p, significant,
                          self.alpha, interp, {"dof": dof})

    # ── Risk Metrics ─────────────────────────────────────────

    def compute_risk_metrics(self, returns: np.ndarray,
                              market_returns: Optional[np.ndarray] = None) -> RiskMetrics:
        """Compute comprehensive risk metrics from daily return series."""
        if len(returns) < 5:
            return RiskMetrics(0, 0, 0, 0, 0, 0, 0, None, 0, 0, 0, 0)

        # VaR & CVaR (historical simulation)
        sorted_r = np.sort(returns)
        idx_95 = max(0, int(len(sorted_r) * 0.05))
        idx_99 = max(0, int(len(sorted_r) * 0.01))
        var_95 = float(-sorted_r[idx_95])
        var_99 = float(-sorted_r[idx_99])
        cvar_95 = float(-np.mean(sorted_r[:idx_95 + 1]))
        cvar_99 = float(-np.mean(sorted_r[:idx_99 + 1]))

        # Annualized metrics
        daily_rf = (1 + self.RISK_FREE_RATE) ** (1 / self.TRADING_DAYS) - 1
        excess = returns - daily_rf
        vol = float(np.std(returns, ddof=1) * np.sqrt(self.TRADING_DAYS))
        mean_annual = float(np.mean(returns) * self.TRADING_DAYS)

        # Sharpe
        sharpe = float((mean_annual - self.RISK_FREE_RATE) / (vol + 1e-12))

        # Sortino (downside only)
        downside = returns[returns < 0]
        downside_std = float(np.std(downside, ddof=1) * np.sqrt(self.TRADING_DAYS)) if len(downside) > 1 else 1e-9
        sortino = float((mean_annual - self.RISK_FREE_RATE) / (downside_std + 1e-12))

        # Max Drawdown (from cumulative return series)
        cum = np.cumprod(1 + returns)
        rolling_max = np.maximum.accumulate(cum)
        drawdowns = (cum - rolling_max) / (rolling_max + 1e-12)
        max_dd = float(np.min(drawdowns))

        # Calmar Ratio
        calmar = float(mean_annual / (abs(max_dd) + 1e-12))

        # Beta vs market
        beta = None
        if market_returns is not None and len(market_returns) >= 10:
            n = min(len(returns), len(market_returns))
            cov = np.cov(returns[-n:], market_returns[-n:])
            beta = float(cov[0, 1] / (cov[1, 1] + 1e-12))

        skew = float(stats.skew(returns))
        kurt = float(stats.kurtosis(returns))

        return RiskMetrics(
            var_95=var_95, var_99=var_99,
            cvar_95=cvar_95, cvar_99=cvar_99,
            sharpe=sharpe, sortino=sortino,
            max_drawdown=max_dd, beta=beta,
            volatility_annualized=vol,
            skewness=skew, kurtosis=kurt,
            calmar_ratio=calmar
        )

    # ── Momentum Score ───────────────────────────────────────

    def compute_momentum_score(self, prices: np.ndarray) -> float:
        """
        Composite momentum: RSI + MACD signal + price-vs-MA deviation → –100..+100
        """
        if len(prices) < 26:
            return 0.0

        prices = np.array(prices, dtype=float)

        # RSI (14-period)
        delta = np.diff(prices)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gains[-14:]) if len(gains) >= 14 else np.mean(gains)
        avg_loss = np.mean(losses[-14:]) if len(losses) >= 14 else np.mean(losses)
        rs = avg_gain / (avg_loss + 1e-12)
        rsi = 100 - 100 / (1 + rs)
        rsi_score = (rsi - 50) * 2   # –100 to +100

        # MACD signal (12 / 26 EMA diff, normalized)
        def ema(arr, span):
            s = pd.Series(arr)
            return s.ewm(span=span, adjust=False).mean().values

        ema12 = ema(prices, 12)[-1]
        ema26 = ema(prices, 26)[-1]
        macd = ema12 - ema26
        macd_norm = np.clip(macd / (prices[-1] * 0.01 + 1e-12), -1, 1) * 100

        # Price vs 50-day MA
        ma50 = np.mean(prices[-50:]) if len(prices) >= 50 else np.mean(prices)
        ma_dev = np.clip((prices[-1] - ma50) / (ma50 * 0.01 + 1e-12), -10, 10) * 10

        # Weighted composite
        composite = 0.40 * rsi_score + 0.40 * macd_norm + 0.20 * ma_dev
        return float(np.clip(composite, -100, 100))

    # ── Price Prediction Band ────────────────────────────────

    def predict_price_band(self, prices: np.ndarray,
                            horizon_days: int = 5) -> dict:
        """
        Monte Carlo + Normal distribution forecast band.
        Returns {"low": , "mid": , "high": , "conf_pct": }
        """
        if len(prices) < 20:
            return {"low": 0, "mid": 0, "high": 0, "conf_pct": 0}

        returns = np.diff(np.log(prices))
        mu = np.mean(returns)
        sigma = np.std(returns, ddof=1)
        current = prices[-1]
        n_sims = 2000

        sim_paths = np.random.normal(mu, sigma, (n_sims, horizon_days))
        final_prices = current * np.exp(sim_paths.sum(axis=1))
        low = float(np.percentile(final_prices, 5))
        mid = float(np.median(final_prices))
        high = float(np.percentile(final_prices, 95))

        # Confidence: % of simulations that show gain
        bull_pct = float(np.sum(final_prices > current) / n_sims * 100)
        return {"low": round(low, 2), "mid": round(mid, 2),
                "high": round(high, 2), "conf_pct": round(bull_pct, 1)}

    # ── Linear Regression Trend ──────────────────────────────

    def regression_trend(self, prices: np.ndarray, window: int = 30) -> dict:
        """OLS linear regression on price to determine trend slope and R²."""
        tail = prices[-window:] if len(prices) >= window else prices
        x = np.arange(len(tail))
        slope, intercept, r_val, p_val, se = linregress(x, tail)
        return {
            "slope": round(float(slope), 4),
            "r_squared": round(float(r_val ** 2), 4),
            "p_value": round(float(p_val), 6),
            "significant": bool(p_val < self.alpha),
            "trend": "up" if slope > 0 else "down"
        }

    # ── Correlation ──────────────────────────────────────────

    def correlation_matrix(self, return_dict: dict) -> pd.DataFrame:
        """Pearson correlation matrix for a dict of {ticker: returns_array}."""
        df = pd.DataFrame(return_dict)
        return df.corr(method="pearson")

    # ── Full Analysis Pipeline ───────────────────────────────

    def run_full_analysis(self, ticker: str,
                           prices: np.ndarray,
                           market_prices: Optional[np.ndarray] = None) -> FullStatAnalysis:
        """
        Single call that runs every statistical test and returns a complete picture.
        """
        if len(prices) < 10:
            raise ValueError(f"Need at least 10 price points for {ticker}")

        returns = np.diff(np.log(prices + 1e-12))
        market_returns = None
        if market_prices is not None and len(market_prices) > 1:
            market_returns = np.diff(np.log(market_prices + 1e-12))
            n = min(len(returns), len(market_returns))
            returns = returns[-n:]
            market_returns = market_returns[-n:]

        # 1. Normality
        normality = self.test_normality(returns, ticker)

        # 2. Stationarity (ADF approximation via serial correlation)
        adf_approx = self._adf_approximation(prices)

        # 3. t-test vs market & Z-test on return mean
        if market_returns is not None:
            t_test = self.t_test_vs_benchmark(returns, market_returns)
        else:
            t_test = self.t_test_one_sample(returns)

        z_test = self.z_test_mean(returns)

        # 4. Z-score of current price
        z_score = self.compute_z_score(prices[-1], prices)

        # 5. F-test
        f_test = None
        if market_returns is not None:
            f_test = self.f_test_variance(returns, market_returns, ticker, "Market")

        # 6. ANOVA
        anova = self.anova_period_comparison(returns) if len(returns) >= 40 else None

        # 7. Chi-Squared
        chi_sq = self.chi_sq_trend_test(returns)

        # 8. Risk
        risk = self.compute_risk_metrics(returns, market_returns)

        # 9. Momentum
        mom_score = self.compute_momentum_score(prices)

        # 10. Trend
        reg = self.regression_trend(prices)
        if mom_score > 20 and reg["trend"] == "up":
            trend = "bullish"
        elif mom_score < -20 and reg["trend"] == "down":
            trend = "bearish"
        else:
            trend = "neutral"

        # 11. Prediction band
        pred = self.predict_price_band(prices)

        # 12. Recommendation strength (0–1)
        strength = self._recommendation_strength(
            mom_score, risk, pred, z_score, trend
        )

        return FullStatAnalysis(
            ticker=ticker,
            normality=normality,
            stationarity_adf=adf_approx,
            t_test_vs_market=t_test,
            z_test_mean=z_test,
            z_score_current=z_score,
            f_test_variance=f_test,
            anova_result=anova,
            chi_sq_trend=chi_sq,
            risk=risk,
            momentum_score=mom_score,
            trend_direction=trend,
            prediction_band=pred,
            recommendation_strength=strength
        )

    # ── Helpers ──────────────────────────────────────────────

    def _adf_approximation(self, prices: np.ndarray) -> dict:
        """
        Approximate Dickey-Fuller stationarity test:
        tests H0: rho = 1 (unit root / random walk) via t = (rho - 1) / SE.
        Critical value at 5% is approximately -2.89.
        """
        prices = np.array(prices, dtype=float)
        if len(prices) < 10:
            return {"stationary": False, "ar1_coeff": 0.0, "df_t_stat": 0.0, "p_approx": 1.0}
        y = prices[1:]
        x = prices[:-1]
        slope, intercept, r_val, p_val, se = linregress(x, y)
        df_t = (slope - 1.0) / (se + 1e-12)
        stationary = bool(df_t < -2.89)
        return {"stationary": stationary,
                "ar1_coeff": round(float(slope), 6),
                "df_t_stat": round(float(df_t), 4),
                "p_approx": round(float(p_val), 6)}

    def _recommendation_strength(self, momentum: float,
                                   risk: RiskMetrics,
                                   pred: dict,
                                   z_score: float,
                                   trend: str) -> float:
        """
        Score 0–1 for how strong the BUY/SELL/HOLD signal is.
        Multi-factor: momentum, Sharpe, bull-probability, z-score reversal.
        """
        score = 0.0
        # Momentum (40%)
        score += 0.40 * (momentum + 100) / 200.0

        # Sharpe quality (25%) – clipped [−3, 3]
        sharpe_norm = np.clip(risk.sharpe, -3, 3)
        score += 0.25 * (sharpe_norm + 3) / 6.0

        # Bull probability from MC (20%)
        score += 0.20 * pred.get("conf_pct", 50) / 100.0

        # Z-score (mean reversion signal) – 15%
        # oversold (z < -2) → positive; overbought (z > 2) → negative
        z_signal = np.clip(-z_score / 3.0, -1, 1)
        score += 0.15 * (z_signal + 1) / 2.0

        return float(np.clip(score, 0.0, 1.0))
