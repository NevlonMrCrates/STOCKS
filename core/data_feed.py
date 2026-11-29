"""
Data Feed Engine
=================
Real-time & streaming data from yfinance (quotes + ticker news),
RSS / Google News Finance (real-time headlines), NewsData.io Finance News API
(/api/1/market), and optional Finnhub / Alpha Vantage.
Designed for minimum latency – concurrent thread-pool fetching + rolling news buffer.
"""

import os
import re
import time
import threading
import logging
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger("data_feed")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s")


def _utcnow_naive() -> datetime:
    """Consistent UTC naive datetime for age calculations across sources."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ─────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────

@dataclass
class Quote:
    ticker: str
    price: float
    open: float
    high: float
    low: float
    volume: int
    prev_close: float
    change_pct: float
    market_cap: float
    pe_ratio: float
    timestamp: datetime = field(default_factory=_utcnow_naive)

    @property
    def is_stale(self) -> bool:
        return (_utcnow_naive() - self.timestamp).total_seconds() > 120


@dataclass
class NewsItem:
    title: str
    source: str
    url: str
    published: datetime          # Always stored as UTC naive
    tickers_mentioned: List[str] = field(default_factory=list)
    sentiment_score: float = 0.0   # –1 (very negative) to +1 (very positive)
    relevance_score: float = 0.5   # 0–1
    summary: str = ""
    provider_tag: str = "rss"      # "newsdata" | "yfinance" | "finnhub" | "rss"


@dataclass
class MarketSnapshot:
    quotes: Dict[str, Quote] = field(default_factory=dict)
    news: List[NewsItem] = field(default_factory=list)
    sp500_return: float = 0.0
    vix: float = 0.0
    fetched_at: datetime = field(default_factory=_utcnow_naive)
    source_counts: Dict[str, int] = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# Quote Fetcher
# ─────────────────────────────────────────────────────────────

class QuoteFetcher:
    """
    Fetches low-latency quotes using yfinance fast_info and optional Finnhub
    real-time quotes.
    """

    def __init__(self):
        self.av_key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
        self.finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
        if self.finnhub_key == "your_finnhub_key_here":
            self.finnhub_key = ""
        self._cache: Dict[str, Quote] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _safe_fi(info, attr: str, default: float = 0.0) -> float:
        try:
            val = getattr(info, attr, default)
            return float(val) if val is not None else float(default)
        except Exception:
            return float(default)

    def fetch_quote_yf(self, ticker: str) -> Optional[Quote]:
        """Primary: yfinance fast_info (low latency, no API key needed)."""
        try:
            t = yf.Ticker(ticker)
            info = t.fast_info
            prev = (self._safe_fi(info, "previous_close")
                    or self._safe_fi(info, "regular_market_previous_close"))
            price = self._safe_fi(info, "last_price")
            if price == 0:
                return None
            change_pct = ((price - prev) / (prev + 1e-9)) * 100 if prev else 0.0

            return Quote(
                ticker=ticker,
                price=price,
                open=self._safe_fi(info, "open"),
                high=self._safe_fi(info, "day_high"),
                low=self._safe_fi(info, "day_low"),
                volume=int(self._safe_fi(info, "last_volume")),
                prev_close=prev,
                change_pct=round(change_pct, 4),
                market_cap=self._safe_fi(info, "market_cap"),
                pe_ratio=0.0,
            )
        except Exception as e:
            logger.warning(f"yfinance quote failed for {ticker}: {e}")
            return None

    def fetch_quote_finnhub(self, ticker: str) -> Optional[Quote]:
        """Real-time Finnhub quote (60 req/min free)."""
        if not self.finnhub_key:
            return None
        try:
            url = f"https://finnhub.io/api/v1/quote?symbol={ticker}&token={self.finnhub_key}"
            r = requests.get(url, timeout=4)
            r.raise_for_status()
            d = r.json()
            price = float(d.get("c", 0) or 0)
            if price == 0:
                return None
            prev = float(d.get("pc", 0) or 0)
            change_pct = ((price - prev) / (prev + 1e-9)) * 100 if prev else 0.0
            return Quote(
                ticker=ticker,
                price=price,
                open=float(d.get("o", 0) or 0),
                high=float(d.get("h", 0) or 0),
                low=float(d.get("l", 0) or 0),
                volume=0,
                prev_close=prev,
                change_pct=round(change_pct, 4),
                market_cap=0.0,
                pe_ratio=0.0,
            )
        except Exception as e:
            logger.debug(f"Finnhub quote failed for {ticker}: {e}")
            return None

    def fetch_many(self, tickers: List[str], max_workers: int = 10) -> Dict[str, Quote]:
        """Concurrent fetch for all tickers."""
        results = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_map = {ex.submit(self._fetch_single, t): t for t in tickers}
            for future in as_completed(future_map):
                ticker = future_map[future]
                try:
                    q = future.result(timeout=10)
                    if q:
                        results[ticker] = q
                        with self._lock:
                            self._cache[ticker] = q
                except Exception as e:
                    logger.warning(f"fetch_many error {ticker}: {e}")
        return results

    def _fetch_single(self, ticker: str) -> Optional[Quote]:
        # Prefer Finnhub real-time price when key is provided, enriched with yf metadata
        if self.finnhub_key:
            q_fh = self.fetch_quote_finnhub(ticker)
            if q_fh and q_fh.price > 0:
                q_yf = self.fetch_quote_yf(ticker)
                if q_yf:
                    q_fh.volume = q_yf.volume
                    q_fh.market_cap = q_yf.market_cap
                return q_fh

        q = self.fetch_quote_yf(ticker)
        if q is None or q.price == 0:
            q = self.fetch_quote_finnhub(ticker)
        return q

    def get_historical(self, ticker: str, period: str = "6mo",
                       interval: str = "1d") -> pd.DataFrame:
        """Historical OHLCV from yfinance."""
        try:
            t = yf.Ticker(ticker)
            df = t.history(period=period, interval=interval)
            return df if not df.empty else pd.DataFrame()
        except Exception as e:
            logger.warning(f"Historical fetch failed {ticker}: {e}")
            return pd.DataFrame()

    def get_sp500_data(self, period: str = "6mo") -> pd.DataFrame:
        return self.get_historical("^GSPC", period=period)

    def get_vix(self) -> float:
        try:
            vix = yf.Ticker("^VIX")
            return self._safe_fi(vix.fast_info, "last_price", 0.0)
        except Exception:
            return 0.0

    def get_cached(self, ticker: str) -> Optional[Quote]:
        with self._lock:
            return self._cache.get(ticker)


# ─────────────────────────────────────────────────────────────
# News Fetcher
# ─────────────────────────────────────────────────────────────

FINANCE_RSS_FEEDS = [
    ("Google Finance",  "https://news.google.com/rss/search?q=stock+market+OR+wall+street+when:1d&hl=en-US&gl=US&ceid=US:en"),
    ("Reuters Business","https://feeds.reuters.com/reuters/businessNews"),
    ("MarketWatch",     "https://feeds.marketwatch.com/marketwatch/topstories"),
    ("Seeking Alpha",   "https://seekingalpha.com/market_currents.xml"),
    ("Yahoo Finance",   "https://finance.yahoo.com/rss/headline"),
    ("CNBC Markets",    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069"),
    ("Bloomberg",       "https://feeds.bloomberg.com/markets/news.rss"),
    ("Investopedia",    "https://www.investopedia.com/feedbuilder/feed/getfeed/?feedName=rss_articles"),
    ("Financial Times", "https://www.ft.com/?format=rss"),
]

BULL_TERMS = {
    "surge", "soar", "rally", "beat", "beats", "outperform", "upgrade", "bullish",
    "record", "growth", "profit", "boom", "breakout", "buyback", "raise", "raises",
    "strong", "accelerat", "rebound", "jump", "gain", "gains", "expand", "approval",
}
BEAR_TERMS = {
    "crash", "plunge", "tumble", "miss", "misses", "downgrade", "bearish", "slump",
    "loss", "losses", "layoff", "layoffs", "lawsuit", "probe", "investigation",
    "cut", "cuts", "warning", "warn", "drop", "drops", "fall", "falls", "decline",
    "bankrupt", "fraud", "recall", "tariffs", "recession", "deficit", "selloff",
}


class NewsFetcher:
    """
    Multi-source real-time news aggregator with ticker matching & instant sentiment.
    Sources:
      1. Live financial RSS feeds (Reuters, CNBC, Google Finance, MarketWatch, etc.)
      2. yfinance real-time per-ticker news (zero delay, no API key)
      3. NewsData.io Finance News API (/api/1/market) when NEWSDATA_API_KEY is set
      4. Finnhub company news when FINNHUB_API_KEY is set
    Maintains a bounded rolling buffer so articles stay visible across refresh cycles.
    """

    COMPANY_MAP = {
        "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
        "amazon": "AMZN", "tesla": "TSLA", "nvidia": "NVDA", "meta": "META",
        "facebook": "META", "netflix": "NFLX", "amd": "AMD", "advanced micro": "AMD",
        "intel": "INTC", "berkshire": "BRK-B", "jpmorgan": "JPM", "visa": "V",
        "mastercard": "MA", "paypal": "PYPL", "salesforce": "CRM", "adobe": "ADBE",
        "disney": "DIS", "boeing": "BA", "ford": "F", "general motors": "GM",
        "walmart": "WMT", "target": "TGT", "exxon": "XOM", "chevron": "CVX",
        "pfizer": "PFE", "johnson": "JNJ", "unh": "UNH", "unitedhealth": "UNH",
        "home depot": "HD", "nike": "NKE", "broadcom": "AVGO", "oracle": "ORCL",
        "palantir": "PLTR", "coinbase": "COIN", "uber": "UBER", "airbnb": "ABNB",
    }

    MAX_BUFFER_ITEMS = 250
    MAX_AGE_SECONDS = 86400   # Keep last 24h in rolling buffer

    def __init__(self, watchlist: List[str]):
        self.watchlist = [w.upper() for w in watchlist]
        self.newsdata_key = os.getenv("NEWSDATA_API_KEY", "").strip()
        if self.newsdata_key == "your_newsdata_api_key_here":
            self.newsdata_key = ""
        self.newsdata_plan = os.getenv("NEWSDATA_PLAN", "auto").strip().lower()
        self.newsdata_poll_interval = int(
            os.getenv("NEWSDATA_POLL_INTERVAL",
                      "60" if self.newsdata_plan == "paid" else "300")
        )
        self._newsdata_force_free = (self.newsdata_plan == "free")
        self._last_newsdata_fetch = 0.0
        self._newsdata_ticker_cursor = 0
        self.newsdata_status = (
            "configured" if self.newsdata_key else "not configured"
        )

        self.finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
        if self.finnhub_key == "your_finnhub_key_here":
            self.finnhub_key = ""

        self._buffer_lock = threading.Lock()
        self._article_buffer: Dict[str, NewsItem] = {}

    # ── Sentiment Helper ─────────────────────────────────────

    @staticmethod
    def _score_text_sentiment(text: str) -> float:
        """Fast local baseline sentiment (-1..+1) using TextBlob + finance lexicon."""
        if not text:
            return 0.0
        tb_score = 0.0
        try:
            from textblob import TextBlob
            tb_score = float(TextBlob(text).sentiment.polarity)
        except Exception:
            pass

        words = set(re.findall(r"[a-z]+", text.lower()))
        bull_hits = sum(1 for w in words if any(w.startswith(b) for b in BULL_TERMS))
        bear_hits = sum(1 for w in words if any(w.startswith(b) for b in BEAR_TERMS))
        lex_score = (bull_hits - bear_hits) / max(bull_hits + bear_hits, 2)

        combined = 0.45 * tb_score + 0.55 * lex_score
        return float(np.clip(combined, -1.0, 1.0))

    # ── RSS Feeds ────────────────────────────────────────────

    def fetch_rss_feed(self, name: str, url: str,
                       max_items: int = 12) -> List[NewsItem]:
        """Fetch and parse a single RSS feed (normalizing UTC timestamps)."""
        items: List[NewsItem] = []
        now_utc = _utcnow_naive()
        try:
            try:
                import feedparser
                feed = feedparser.parse(url)
                for e in feed.entries[:max_items]:
                    pub = e.get("published_parsed") or e.get("updated_parsed")
                    pub_dt = datetime(*pub[:6]) if pub else now_utc
                    if (now_utc - pub_dt).total_seconds() > self.MAX_AGE_SECONDS:
                        continue
                    title = (e.get("title", "") or "").strip()
                    summary = re.sub(r"<[^>]+>", "", e.get("summary", "") or "")[:300]
                    link = (e.get("link", "") or "").strip()
                    if not title:
                        continue
                    item = NewsItem(
                        title=title,
                        source=name,
                        url=link,
                        published=pub_dt,
                        summary=summary,
                        sentiment_score=self._score_text_sentiment(f"{title}. {summary}"),
                        provider_tag="rss",
                    )
                    item.tickers_mentioned = self._extract_tickers(f"{title} {summary}")
                    items.append(item)
            except ImportError:
                r = requests.get(url, timeout=5,
                                 headers={"User-Agent": "Mozilla/5.0"})
                titles = re.findall(r"<title><!\[CDATA\[(.*?)\]\]></title>", r.text)
                links = re.findall(r"<link>(https?://[^<]+)</link>", r.text)
                for i, title in enumerate(titles[:max_items]):
                    link = links[i] if i < len(links) else ""
                    item = NewsItem(
                        title=title.strip(),
                        source=name,
                        url=link.strip(),
                        published=now_utc,
                        summary="",
                        sentiment_score=self._score_text_sentiment(title),
                        provider_tag="rss",
                    )
                    item.tickers_mentioned = self._extract_tickers(title)
                    items.append(item)
        except Exception as e:
            logger.debug(f"RSS fetch error [{name}]: {e}")
        return items

    # ── yfinance Real-Time Ticker News ───────────────────────

    def fetch_yfinance_news(self, ticker: str, max_items: int = 8) -> List[NewsItem]:
        """Real-time Yahoo Finance ticker news (no API key required)."""
        items: List[NewsItem] = []
        now_utc = _utcnow_naive()
        try:
            raw_news = yf.Ticker(ticker).news or []
            for entry in raw_news[:max_items]:
                # yfinance >=0.2.50 nests fields under "content"; older versions are flat
                content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
                title = (content.get("title") or "").strip()
                if not title:
                    continue

                summary = (content.get("summary") or content.get("description") or "")[:300]
                provider = content.get("provider")
                source = (
                    provider.get("displayName", "Yahoo Finance")
                    if isinstance(provider, dict)
                    else (content.get("publisher") or "Yahoo Finance")
                )
                canon = content.get("canonicalUrl")
                link = (
                    canon.get("url", "")
                    if isinstance(canon, dict)
                    else (content.get("link") or "")
                )

                pub_dt = now_utc
                pub_raw = content.get("pubDate") or content.get("displayTime")
                if isinstance(pub_raw, str) and pub_raw:
                    try:
                        pub_dt = datetime.fromisoformat(
                            pub_raw.replace("Z", "+00:00")
                        ).astimezone(timezone.utc).replace(tzinfo=None)
                    except Exception:
                        pass
                elif isinstance(content.get("providerPublishTime"), (int, float)):
                    pub_dt = datetime.fromtimestamp(
                        content["providerPublishTime"], tz=timezone.utc
                    ).replace(tzinfo=None)

                if (now_utc - pub_dt).total_seconds() > self.MAX_AGE_SECONDS:
                    continue

                item = NewsItem(
                    title=title,
                    source=source,
                    url=link,
                    published=pub_dt,
                    summary=summary,
                    sentiment_score=self._score_text_sentiment(f"{title}. {summary}"),
                    relevance_score=0.85,
                    provider_tag="yfinance",
                )
                extracted = self._extract_tickers(f"{title} {summary}")
                if ticker not in extracted:
                    extracted.insert(0, ticker)
                item.tickers_mentioned = extracted
                items.append(item)
        except Exception as e:
            logger.debug(f"yfinance news error {ticker}: {e}")
        return items

    # ── NewsData.io Finance News API (/api/1/market) ─────────

    def _is_paid_placeholder(self, value) -> bool:
        return isinstance(value, str) and "ONLY AVAILABLE IN PAID" in value.upper()

    def _parse_newsdata_sentiment(self, art: dict, fallback_text: str) -> float:
        """
        Parse NewsData.io sentiment across both nested `ai.sentiment` and flat
        `sentiment` / `sentiment_stats` formats, falling back to local NLP.
        """
        # 1. Nested ai.sentiment structure
        ai_block = art.get("ai")
        if isinstance(ai_block, dict):
            sent_obj = ai_block.get("sentiment")
            if isinstance(sent_obj, dict):
                scores = sent_obj.get("score")
                if isinstance(scores, dict):
                    pos = float(scores.get("positive", 0) or 0)
                    neg = float(scores.get("negative", 0) or 0)
                    if pos + neg > 0:
                        return float(np.clip((pos - neg) / 100.0, -1.0, 1.0))
                lbl = str(sent_obj.get("label", "")).lower()
                if lbl == "positive":
                    return 0.65
                if lbl == "negative":
                    return -0.65

        # 2. Flat sentiment_stats / sentiment fields
        stats = art.get("sentiment_stats")
        if isinstance(stats, dict):
            pos = float(stats.get("positive", 0) or 0)
            neg = float(stats.get("negative", 0) or 0)
            if pos + neg > 0:
                # Some plans return 0-100, some 0-1
                scale = 100.0 if max(pos, neg) > 1.0 else 1.0
                return float(np.clip((pos - neg) / scale, -1.0, 1.0))

        nd_sent = art.get("sentiment")
        if isinstance(nd_sent, str) and not self._is_paid_placeholder(nd_sent):
            lbl = nd_sent.lower().strip()
            if lbl == "positive":
                return 0.6
            if lbl == "negative":
                return -0.6
            if lbl == "neutral":
                return 0.0

        return self._score_text_sentiment(fallback_text)

    def _request_newsdata(self, params: dict) -> Optional[dict]:
        """Execute GET /api/1/market with automatic free-tier fallback on 403/422."""
        r = requests.get(
            "https://newsdata.io/api/1/market",
            params=params,
            timeout=10,
            headers={"X-ACCESS-KEY": self.newsdata_key},
        )
        if r.status_code == 401:
            self.newsdata_status = "invalid key (401)"
            logger.warning("NewsData.io rejected NEWSDATA_API_KEY (401 Unauthorized).")
            return {}
        if r.status_code in (403, 422):
            body_lower = r.text.lower()
            if any(k in body_lower for k in ("paid", "plan", "size", "full_content",
                                              "removeduplicate", "timeframe", "unsupported")):
                self._newsdata_force_free = True
                logger.info("NewsData.io detected free-tier limits; switching to free-tier parameters.")
                return None
        if r.status_code == 429:
            self.newsdata_status = "rate-limited (429)"
            logger.warning("NewsData.io rate limit hit (429); backing off until next poll.")
            return {}
        r.raise_for_status()
        data = r.json()
        if data.get("status") == "error":
            msg = str(data.get("results", {})).lower()
            if "plan" in msg or "paid" in msg or "size" in msg:
                self._newsdata_force_free = True
                return None
            self.newsdata_status = f"api error"
            logger.warning(f"NewsData.io error response: {data}")
            return {}
        return data

    def fetch_newsdata(self, query: str = "",
                       market_ids: Optional[List[str]] = None,
                       timeframe: int = 24,
                       size: int = 50) -> List[NewsItem]:
        """
        NewsData.io Finance News API – GET https://newsdata.io/api/1/market
        Supports both Paid (size<=50, full_content=1, removeduplicate=1) and
        Free (size<=10, q<=100 chars, no full_content) tiers automatically.
        Note: Does NOT pass `nextPage` across polling cycles so each poll always
        retrieves the newest breaking articles.
        """
        if not self.newsdata_key:
            return []

        now_utc = _utcnow_naive()

        def _build_params(free_mode: bool) -> dict:
            p: dict = {
                "apikey": self.newsdata_key,
                "language": "en",
                "size": min(size, 10) if free_mode else min(size, 50),
            }
            if market_ids:
                # Max 5 market_ids on Free/Basic, up to 10 on Pro/Corp
                cap = 5 if free_mode else 10
                p["market_id"] = ",".join(market_ids[:cap])
            elif query:
                # Free tier caps query string `q` at 100 chars
                p["q"] = query[:95] if free_mode else query[:500]
            else:
                p["q"] = "stock market OR earnings"

            if not free_mode:
                p["full_content"] = 1
                p["removeduplicate"] = 1
                p["sort"] = "pubdatedesc"
                if not market_ids:
                    p["timeframe"] = min(timeframe, 48)
            return p

        try:
            data = self._request_newsdata(_build_params(self._newsdata_force_free))
            if data is None and self._newsdata_force_free:
                # Retry once immediately with free-tier-compatible params
                data = self._request_newsdata(_build_params(True))

            if not data or not isinstance(data, dict):
                return []

            self.newsdata_status = (
                f"active ({'free-tier' if self._newsdata_force_free else 'paid-tier'})"
            )

            items: List[NewsItem] = []
            for art in data.get("results", []) or []:
                title = (art.get("title") or "").strip()
                link = (art.get("link") or "").strip()
                if not title:
                    continue

                pub_str = art.get("pubDate", "")
                try:
                    pub_dt = datetime.strptime(pub_str, "%Y-%m-%d %H:%M:%S")
                except Exception:
                    pub_dt = now_utc

                if (now_utc - pub_dt).total_seconds() > self.MAX_AGE_SECONDS:
                    continue

                desc = art.get("description") or ""
                if self._is_paid_placeholder(desc):
                    desc = ""
                content = art.get("content") or ""
                if self._is_paid_placeholder(content):
                    content = ""

                full_text = f"{title}. {desc} {content}".strip()
                sentiment_score = self._parse_newsdata_sentiment(art, full_text)

                # Combine native NewsData ticker / market_id tags + text extraction
                tickers = set(self._extract_tickers(full_text))
                for tk in (art.get("ticker") or []):
                    if isinstance(tk, str) and tk.upper() in self.watchlist:
                        tickers.add(tk.upper())
                for mid in (art.get("market_id") or []):
                    if isinstance(mid, str) and "-" in mid:
                        sym = mid.split("-")[0].upper()
                        if sym in self.watchlist:
                            tickers.add(sym)

                item = NewsItem(
                    title=title,
                    source=str(art.get("source_id") or "NewsData.io"),
                    url=link,
                    published=pub_dt,
                    tickers_mentioned=list(tickers),
                    sentiment_score=sentiment_score,
                    relevance_score=0.9 if tickers else 0.6,
                    summary=(desc or content)[:300],
                    provider_tag="newsdata",
                )
                items.append(item)

            logger.info(f"NewsData.io fetched {len(items)} market articles")
            return items

        except Exception as e:
            self.newsdata_status = "error"
            logger.warning(f"NewsData.io fetch error: {e}")
            return []

    def _poll_newsdata_if_due(self) -> List[NewsItem]:
        """
        Poll NewsData.io respecting NEWSDATA_POLL_INTERVAL so free-tier keys
        (200 credits/day, 30/15min) are never exhausted by 30s quote cycles.
        """
        if not self.newsdata_key:
            return []
        now = time.time()
        if now - self._last_newsdata_fetch < self.newsdata_poll_interval:
            return []

        self._last_newsdata_fetch = now
        items: List[NewsItem] = []

        # 1. Broad financial & market breaking news (1 credit)
        items.extend(self.fetch_newsdata(query="stock market OR earnings OR Fed"))

        # 2. Rotating watchlist query batch (1 credit, <=95 chars for free tier)
        if self.watchlist:
            batch_size = min(5, len(self.watchlist))
            start = self._newsdata_ticker_cursor % len(self.watchlist)
            batch = (self.watchlist + self.watchlist)[start:start + batch_size]
            self._newsdata_ticker_cursor = (start + batch_size) % len(self.watchlist)
            q_str = " OR ".join(dict.fromkeys(batch))
            items.extend(self.fetch_newsdata(query=q_str))

        return items

    # ── Finnhub News ─────────────────────────────────────────

    def fetch_finnhub_news(self, ticker: str, days_back: int = 1) -> List[NewsItem]:
        """Finnhub company-specific news."""
        if not self.finnhub_key:
            return []
        try:
            now_utc = _utcnow_naive()
            end = now_utc.strftime("%Y-%m-%d")
            start = (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%d")
            url = (f"https://finnhub.io/api/v1/company-news"
                   f"?symbol={ticker}&from={start}&to={end}&token={self.finnhub_key}")
            r = requests.get(url, timeout=5)
            r.raise_for_status()
            items = []
            for art in (r.json() or [])[:12]:
                title = (art.get("headline") or "").strip()
                if not title:
                    continue
                summary = (art.get("summary") or "")[:300]
                pub_dt = datetime.fromtimestamp(
                    art.get("datetime", time.time()), tz=timezone.utc
                ).replace(tzinfo=None)
                item = NewsItem(
                    title=title,
                    source=art.get("source", "Finnhub"),
                    url=art.get("url", ""),
                    published=pub_dt,
                    summary=summary,
                    tickers_mentioned=[ticker],
                    sentiment_score=self._score_text_sentiment(f"{title}. {summary}"),
                    relevance_score=0.9,
                    provider_tag="finnhub",
                )
                items.append(item)
            return items
        except Exception as e:
            logger.debug(f"Finnhub news error {ticker}: {e}")
            return []

    # ── Combined Concurrent Fetch + Rolling Buffer ───────────

    def fetch_all(self, include_rss: bool = True,
                  include_yfinance: bool = True) -> List[NewsItem]:
        """Concurrent multi-source news fetch merged into a rolling 24h buffer."""
        fresh_items: List[NewsItem] = []

        with ThreadPoolExecutor(max_workers=14) as ex:
            futures = {}
            if include_rss:
                for name, url in FINANCE_RSS_FEEDS:
                    futures[ex.submit(self.fetch_rss_feed, name, url)] = f"rss:{name}"

            if include_yfinance:
                for ticker in self.watchlist[:10]:
                    futures[ex.submit(self.fetch_yfinance_news, ticker)] = f"yf:{ticker}"

            if self.newsdata_key:
                futures[ex.submit(self._poll_newsdata_if_due)] = "newsdata"

            if self.finnhub_key:
                for ticker in self.watchlist[:5]:
                    futures[ex.submit(self.fetch_finnhub_news, ticker)] = f"fh:{ticker}"

            for future in as_completed(futures):
                try:
                    items = future.result(timeout=12)
                    if items:
                        fresh_items.extend(items)
                except Exception:
                    pass

        # Upsert into rolling buffer and prune old/overflow items
        now_utc = _utcnow_naive()
        with self._buffer_lock:
            for item in fresh_items:
                key = item.url or item.title[:80].lower().strip()
                if not key:
                    continue
                existing = self._article_buffer.get(key)
                if existing:
                    # Merge ticker tags & keep richer provider/sentiment
                    merged_tickers = list(set(existing.tickers_mentioned) | set(item.tickers_mentioned))
                    existing.tickers_mentioned = merged_tickers
                    if item.provider_tag == "newsdata" or abs(item.sentiment_score) > abs(existing.sentiment_score):
                        existing.sentiment_score = item.sentiment_score
                    if len(item.summary) > len(existing.summary):
                        existing.summary = item.summary
                else:
                    self._article_buffer[key] = item

            # Prune stale (>24h) and dedup by title prefix
            valid = [
                it for it in self._article_buffer.values()
                if (now_utc - it.published).total_seconds() <= self.MAX_AGE_SECONDS
            ]
            valid.sort(key=lambda x: x.published, reverse=True)

            seen_titles: set = set()
            deduped: List[NewsItem] = []
            for it in valid:
                tkey = it.title[:60].lower().strip()
                if tkey and tkey not in seen_titles:
                    seen_titles.add(tkey)
                    deduped.append(it)
                if len(deduped) >= self.MAX_BUFFER_ITEMS:
                    break

            # Rebuild bounded dict
            self._article_buffer = {
                (it.url or it.title[:80].lower().strip()): it
                for it in deduped
            }
            return list(deduped)

    def _extract_tickers(self, text: str) -> List[str]:
        """Find ticker symbols and company names in text."""
        text_upper = text.upper()
        text_lower = text.lower()
        found = set()

        ticker_pattern = re.findall(r'\$([A-Z]{1,5})\b|\b([A-Z]{2,5})\b', text_upper)
        for groups in ticker_pattern:
            for t in groups:
                if t in self.watchlist:
                    found.add(t)

        for company, ticker in self.COMPANY_MAP.items():
            if company in text_lower and ticker in self.watchlist:
                found.add(ticker)

        return list(found)


# ─────────────────────────────────────────────────────────────
# Live Market State (thread-safe singleton)
# ─────────────────────────────────────────────────────────────

class LiveMarketState:
    """
    Thread-safe state container. The background refresh thread writes here;
    the UI/AI layer reads here with no blocking.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.snapshot = MarketSnapshot()
        self.historical: Dict[str, pd.DataFrame] = {}
        self.sp500_hist: pd.DataFrame = pd.DataFrame()
        self._update_callbacks: List = []

    def update(self, snapshot: MarketSnapshot,
               historical: Optional[Dict[str, pd.DataFrame]] = None,
               sp500: Optional[pd.DataFrame] = None):
        with self._lock:
            self.snapshot = snapshot
            if historical:
                self.historical.update(historical)
            if sp500 is not None and not sp500.empty:
                self.sp500_hist = sp500
        for cb in self._update_callbacks:
            try:
                cb(snapshot)
            except Exception:
                pass

    def get_snapshot(self) -> MarketSnapshot:
        with self._lock:
            return self.snapshot

    def get_historical_df(self, ticker: str) -> pd.DataFrame:
        with self._lock:
            df = self.historical.get(ticker)
            return df.copy() if df is not None else pd.DataFrame()

    def get_prices(self, ticker: str) -> np.ndarray:
        with self._lock:
            df = self.historical.get(ticker, pd.DataFrame())
            if df.empty:
                return np.array([])
            return df["Close"].dropna().values

    def get_sp500_prices(self) -> np.ndarray:
        with self._lock:
            if self.sp500_hist.empty:
                return np.array([])
            return self.sp500_hist["Close"].dropna().values

    def register_callback(self, fn):
        self._update_callbacks.append(fn)


# ─────────────────────────────────────────────────────────────
# Background Refresh Loop
# ─────────────────────────────────────────────────────────────

class DataFeedEngine:
    """
    Orchestrates all data fetching in a background thread.
    Call start() to begin continuous refresh.
    """

    def __init__(self, watchlist: List[str],
                 refresh_interval: int = 30):
        self.watchlist = watchlist
        self.refresh_interval = max(10, refresh_interval)
        self.quote_fetcher = QuoteFetcher()
        self.news_fetcher = NewsFetcher(watchlist)
        self.state = LiveMarketState()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_hist_refresh = 0.0

    def start(self):
        """Start the background feed loop."""
        logger.info("▶ DataFeedEngine starting …")
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="DataFeedEngine")
        self._thread.start()

    def stop(self):
        """Signal the background thread to stop."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=15)
        logger.info("■ DataFeedEngine stopped.")

    def _loop(self):
        """Main refresh loop – runs until stop() is called."""
        while not self._stop_event.is_set():
            loop_start = time.time()
            try:
                self._refresh_cycle()
            except Exception as e:
                logger.error(f"Feed loop error: {e}", exc_info=True)
            elapsed = time.time() - loop_start
            sleep_time = max(0.0, self.refresh_interval - elapsed)
            self._stop_event.wait(timeout=sleep_time)

    def _refresh_cycle(self):
        """One complete refresh: quotes + news (+ historical every 5 min)."""
        now = time.time()

        # 1. Quotes + market benchmarks concurrently
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_quotes = ex.submit(self.quote_fetcher.fetch_many, self.watchlist)
            f_vix = ex.submit(self.quote_fetcher.get_vix)
            f_sp = ex.submit(self.quote_fetcher.fetch_quote_yf, "^GSPC")
            f_news = ex.submit(self.news_fetcher.fetch_all)

            quotes = f_quotes.result(timeout=15)
            vix = f_vix.result(timeout=10)
            sp500_q = f_sp.result(timeout=10)
            news_items = f_news.result(timeout=20)

        sp500_ret = sp500_q.change_pct / 100 if sp500_q else 0.0

        source_counts: Dict[str, int] = {}
        for it in news_items:
            source_counts[it.provider_tag] = source_counts.get(it.provider_tag, 0) + 1

        # 2. Historical prices – refresh every 5 minutes
        historical_update = {}
        if now - self._last_hist_refresh > 300:
            with ThreadPoolExecutor(max_workers=8) as ex:
                fut_map = {
                    ex.submit(self.quote_fetcher.get_historical, t): t
                    for t in self.watchlist
                }
                for f in as_completed(fut_map):
                    t = fut_map[f]
                    try:
                        df = f.result(timeout=15)
                        if not df.empty:
                            historical_update[t] = df
                    except Exception:
                        pass
            sp500 = self.quote_fetcher.get_sp500_data()
            self._last_hist_refresh = now
        else:
            sp500 = None

        snapshot = MarketSnapshot(
            quotes=quotes,
            news=news_items,
            sp500_return=sp500_ret,
            vix=vix,
            source_counts=source_counts,
        )
        self.state.update(snapshot, historical_update, sp500)
        logger.info(
            f"✔ Cycle done – {len(quotes)} quotes, {len(news_items)} news "
            f"({source_counts}), VIX={vix:.2f}"
        )
