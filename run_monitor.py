"""
Standalone CLI monitor (no Streamlit).
Run:  python run_monitor.py
Outputs rich terminal tables + logs, good for headless/server environments.
"""

import os
import sys
import time
import signal
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.live import Live
from rich.layout import Layout

from core.orchestrator import RecommendationOrchestrator, TickerReport

console = Console()

ACTION_COLOR = {
    "STRONG BUY":  "bold green",
    "BUY":         "green",
    "HOLD":        "yellow",
    "SELL":        "red",
    "STRONG SELL": "bold red",
}

RISK_COLOR = {
    "LOW": "green", "MODERATE": "yellow",
    "HIGH": "red", "EXTREME": "bold red on white",
}


def fmt_price(v: float) -> str:
    return f"${v:,.2f}"

def fmt_pct(v: float) -> str:
    return f"{'+' if v >= 0 else ''}{v:.2f}%"


def build_summary_table(reports: dict) -> Table:
    t = Table(title="📈 Stock Intelligence Advisor – Live Recommendations",
              border_style="blue", header_style="bold cyan")
    t.add_column("Ticker", style="bold white", width=8)
    t.add_column("Price",  justify="right", width=10)
    t.add_column("Chg%",   justify="right", width=8)
    t.add_column("Action", justify="center", width=14)
    t.add_column("Conf%",  justify="right", width=7)
    t.add_column("Target", justify="right", width=10)
    t.add_column("Stop",   justify="right", width=10)
    t.add_column("R:R",    justify="right", width=6)
    t.add_column("Risk",   justify="center", width=10)
    t.add_column("Sharpe", justify="right", width=8)
    t.add_column("Mom",    justify="right", width=6)
    t.add_column("Sent",   justify="right", width=6)
    t.add_column("Updated", width=12)

    for ticker, r in sorted(reports.items()):
        q   = r.quote
        rec = r.recommendation
        stat = r.stat
        sent = r.sentiment

        price_str  = fmt_price(q.price) if q else "—"
        chg_str    = fmt_pct(q.change_pct) if q else "—"
        chg_color  = "green" if (q and q.change_pct > 0) else "red"
        action_str = rec.action if rec else "ANALYZING"
        action_col = ACTION_COLOR.get(action_str, "white")
        conf_str   = f"{rec.confidence:.0%}" if rec else "—"
        tgt_str    = fmt_price(rec.target_price) if rec else "—"
        stop_str   = fmt_price(rec.stop_loss) if rec else "—"
        rr_str     = f"{rec.risk_reward_ratio:.2f}x" if rec else "—"
        risk_str   = r.risk.name if r.risk else "—"
        risk_col   = RISK_COLOR.get(risk_str, "white")
        sharpe_str = f"{stat.risk.sharpe:.2f}" if stat else "—"
        mom_str    = f"{stat.momentum_score:.0f}" if stat else "—"
        sent_str   = f"{sent.overall_score:+.2f}" if sent else "—"
        sent_col   = "green" if sent and sent.overall_score > 0.1 else \
                     "red" if sent and sent.overall_score < -0.1 else "yellow"
        upd_str    = r.last_updated.strftime("%H:%M:%S")

        t.add_row(
            ticker,
            price_str,
            Text(chg_str, style=chg_color),
            Text(action_str, style=action_col),
            conf_str,
            tgt_str,
            stop_str,
            rr_str,
            Text(risk_str, style=risk_col),
            sharpe_str,
            mom_str,
            Text(sent_str, style=sent_col),
            upd_str,
        )
    return t


def build_stat_panel(r: TickerReport) -> Panel:
    if not r.stat:
        return Panel("No stats yet", title=f"[cyan]{r.ticker} Stats[/cyan]")
    stat = r.stat
    rk   = stat.risk
    lines = [
        f"[yellow]Normality:[/yellow] {stat.normality.interpretation[:70]}",
        f"[yellow]t-Test:[/yellow]    {stat.t_test_vs_market.interpretation[:70]}",
        f"[yellow]Z-Test:[/yellow]    {stat.z_test_mean.interpretation[:70]}",
        f"[yellow]Z-score:[/yellow]   {stat.z_score_current:.3f}",
    ]
    if stat.f_test_variance:
        lines.append(f"[yellow]F-Test:[/yellow]    {stat.f_test_variance.interpretation[:70]}")
    if stat.anova_result:
        lines.append(f"[yellow]ANOVA:[/yellow]     {stat.anova_result.interpretation[:70]}")
    if stat.chi_sq_trend:
        lines.append(f"[yellow]Chi-Sq:[/yellow]    {stat.chi_sq_trend.interpretation[:70]}")
    lines += [
        "",
        f"Sharpe={rk.sharpe:.2f}  Sortino={rk.sortino:.2f}  Beta={rk.beta:.2f}" if rk.beta else f"Sharpe={rk.sharpe:.2f}  Sortino={rk.sortino:.2f}",
        f"VaR95%={rk.var_95:.2%}  CVaR95%={rk.cvar_95:.2%}  MaxDD={rk.max_drawdown:.2%}",
        f"Volatility={rk.volatility_annualized:.2%}  Skew={rk.skewness:.2f}  Kurt={rk.kurtosis:.2f}",
        f"Momentum={stat.momentum_score:.1f}  Trend={stat.trend_direction}",
        "",
        f"[magenta]MC Forecast (5d):[/magenta] Low={fmt_price(stat.prediction_band.get('low',0))}  Mid={fmt_price(stat.prediction_band.get('mid',0))}  High={fmt_price(stat.prediction_band.get('high',0))}  ({stat.prediction_band.get('conf_pct',0):.0f}% bull)",
    ]
    return Panel("\n".join(lines), title=f"[cyan]{r.ticker} Statistical Analysis[/cyan]",
                 border_style="cyan")


def build_predictions_panel(r: TickerReport) -> Panel:
    if not r.recommendation or not r.recommendation.predictions:
        return Panel("No predictions", title="[magenta]Predictions[/magenta]")
    preds = r.recommendation.predictions
    dir_icon = {"up": "🔺", "down": "🔻", "flat": "➡"}
    lines = []
    for p in preds:
        lines.append(
            f"{dir_icon.get(p.direction,'➡')} [bold]{p.horizon:10}[/bold] "
            f"{fmt_price(p.target_price):>10} "
            f"(conf={p.confidence:.0%})\n"
            f"   {p.rationale[:90]}"
        )
    return Panel("\n".join(lines), title="[magenta]Multi-Step Predictions[/magenta]",
                 border_style="magenta")


def build_news_panel(orch: RecommendationOrchestrator, n: int = 10) -> Panel:
    snap = orch.state.get_snapshot()
    if not snap.news:
        return Panel("No news yet …", title="[blue]Latest News[/blue]")
    lines = []
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    for item in snap.news[:n]:
        age_secs = max(0, int((now_utc - item.published).total_seconds()))
        age_str = f"{age_secs // 60}m" if age_secs < 3600 else f"{age_secs // 3600}h"
        sent_color = "green" if item.sentiment_score > 0.1 else "red" if item.sentiment_score < -0.1 else "yellow"
        tickers = ",".join(item.tickers_mentioned) or "general"
        lines.append(
            f"[{sent_color}]●[/{sent_color}] [{item.provider_tag}] [{age_str}] [cyan]{tickers}[/cyan] "
            f"{item.title[:75]}{'…' if len(item.title) > 75 else ''}"
        )
    return Panel("\n".join(lines), title="[blue]📰 Real-Time News[/blue]",
                 border_style="blue")


def run_cli():
    console.print("[bold green]🚀 Starting Stock Intelligence Advisor …[/bold green]")
    orch = RecommendationOrchestrator()

    # Graceful shutdown
    running = True
    def _sig(sig, frame):
        nonlocal running
        running = False
        orch.stop()
        console.print("[yellow]Shutting down …[/yellow]")
        sys.exit(0)
    signal.signal(signal.SIGINT, _sig)

    orch.start()
    console.print("[green]✔ System running. Press Ctrl+C to stop.[/green]\n")

    # Pick first ticker for detailed stats
    focus = orch.watchlist[0] if orch.watchlist else None

    with Live(console=console, refresh_per_second=0.5, screen=True) as live:
        while running:
            reports = orch.get_reports()
            layout = Layout()
            layout.split_column(
                Layout(build_summary_table(reports), name="table"),
                Layout(name="bottom")
            )
            bottom_panels = []
            if focus and focus in reports:
                bottom_panels.append(build_stat_panel(reports[focus]))
                bottom_panels.append(build_predictions_panel(reports[focus]))
            bottom_panels.append(build_news_panel(orch, 8))
            if bottom_panels:
                layout["bottom"].split_row(*[Layout(p) for p in bottom_panels])
            live.update(layout)
            time.sleep(5)


if __name__ == "__main__":
    run_cli()
