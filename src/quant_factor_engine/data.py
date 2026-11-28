"""Deterministic market OHLCV + financial news generator and SQLite storage layer."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SYMBOLS = [
    "NVDA", "AMD", "TSM", "AVGO", "INTC",
    "AAPL", "MSFT", "GOOGL", "META", "AMZN",
    "JPM", "GS", "BAC", "V", "MA",
    "XOM", "CVX", "LLY", "JNJ", "UNH",
]

POSITIVE_TEMPLATES = [
    "{sym} beats quarterly earnings estimates as data-center demand surges",
    "{sym} raises full-year revenue guidance on strong margin expansion",
    "{sym} announces major AI infrastructure partnership and share buyback",
    "{sym} posts record operating cash flow and upgrades outlook",
]

NEGATIVE_TEMPLATES = [
    "{sym} misses revenue consensus amid supply chain bottleneck",
    "{sym} cuts margin guidance as regulatory probe weighs on outlook",
    "{sym} warns of softening enterprise demand and inventory overhang",
    "{sym} faces downgrade following weaker-than-expected quarterly bookings",
]

NEUTRAL_TEMPLATES = [
    "{sym} schedules annual investor day to discuss capital allocation",
    "{sym} maintains quarterly dividend in line with market expectations",
]


@dataclass(frozen=True)
class MarketDataset:
    """Container for daily OHLCV prices and timestamped financial news."""

    prices: pd.DataFrame
    news: pd.DataFrame


def generate_synthetic_market(
    seed: int = 42,
    n_days: int = 252,
    symbols: Optional[List[str]] = None,
) -> MarketDataset:
    """Generate realistic multi-asset OHLCV & news with embedded momentum and sentiment alpha."""
    rng = np.random.default_rng(seed)
    syms = symbols or SYMBOLS
    dates = pd.bdate_range("2025-01-02", periods=n_days)

    price_rows: List[Dict] = []
    news_rows: List[Dict] = []

    # Latent persistent alpha per symbol that decays & rotates across regimes
    latent_drift = rng.normal(0.0, 0.0005, size=len(syms))
    closes = np.full(len(syms), 100.0) + rng.uniform(-25.0, 60.0, size=len(syms))

    for t_idx, dt in enumerate(dates):
        date_str = dt.strftime("%Y-%m-%d")
        # Periodic regime rotation every ~35 trading days
        if t_idx > 0 and t_idx % 35 == 0:
            latent_drift = 0.25 * latent_drift + rng.normal(0.0, 0.0007, size=len(syms))

        # Realistic market regime: occasional pullback weeks + normal volatility
        regime_bias = -0.0025 if (60 <= t_idx <= 78 or 155 <= t_idx <= 170) else 0.0004
        market_shock = rng.normal(regime_bias, 0.0095)

        for s_idx, sym in enumerate(syms):
            # News event occurs ~18% of trading days and carries modest predictive signal
            news_signal = 0.0
            if rng.random() < 0.18:
                polarity = 1 if (latent_drift[s_idx] + rng.normal(0, 0.0014)) > 0 else -1
                if rng.random() < 0.20:
                    polarity = 0
                if polarity > 0:
                    headline = POSITIVE_TEMPLATES[int(rng.integers(0, len(POSITIVE_TEMPLATES)))].format(sym=sym)
                    news_signal = 0.0016
                elif polarity < 0:
                    headline = NEGATIVE_TEMPLATES[int(rng.integers(0, len(NEGATIVE_TEMPLATES)))].format(sym=sym)
                    news_signal = -0.0016
                else:
                    headline = NEUTRAL_TEMPLATES[int(rng.integers(0, len(NEUTRAL_TEMPLATES)))].format(sym=sym)

                news_rows.append({
                    "date": date_str,
                    "symbol": sym,
                    "headline": headline,
                })

            # Combine market, modest persistent drift, and realistic idiosyncratic noise
            idio = rng.normal(0.0, 0.0175)
            ret = market_shock + latent_drift[s_idx] + idio
            latent_drift[s_idx] = 0.90 * latent_drift[s_idx] + 0.18 * news_signal

            open_p = closes[s_idx] * (1.0 + rng.normal(0.0, 0.002))
            close_p = max(5.0, closes[s_idx] * (1.0 + ret))
            high_p = max(open_p, close_p) * (1.0 + abs(rng.normal(0.0, 0.005)))
            low_p = min(open_p, close_p) * (1.0 - abs(rng.normal(0.0, 0.005)))
            volume = int(1_000_000 * (1.0 + abs(ret) * 25.0) * rng.uniform(0.7, 1.4))
            closes[s_idx] = close_p

            price_rows.append({
                "date": date_str,
                "symbol": sym,
                "open": round(float(open_p), 4),
                "high": round(float(high_p), 4),
                "low": round(float(low_p), 4),
                "close": round(float(close_p), 4),
                "volume": volume,
            })

    return MarketDataset(
        prices=pd.DataFrame(price_rows),
        news=pd.DataFrame(news_rows),
    )


class MarketStore:
    """SQLite-backed store for OHLCV market data, news, and backtest audit logs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS ohlcv (
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume INTEGER NOT NULL,
                PRIMARY KEY (date, symbol)
            );
            CREATE TABLE IF NOT EXISTS news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                headline TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS backtest_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                factor_name TEXT NOT NULL,
                sharpe REAL NOT NULL,
                cagr REAL NOT NULL,
                max_drawdown REAL NOT NULL,
                cost_bps REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def save_dataset(self, dataset: MarketDataset) -> None:
        """Persist OHLCV and news DataFrames into SQLite."""
        self._conn.execute("DELETE FROM ohlcv")
        self._conn.execute("DELETE FROM news")
        dataset.prices.to_sql("ohlcv", self._conn, if_exists="append", index=False)
        if not dataset.news.empty:
            dataset.news.to_sql("news", self._conn, if_exists="append", index=False)
        self._conn.commit()

    def load_prices(self, symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """Query OHLCV prices ordered by date and symbol."""
        if symbols:
            placeholders = ",".join("?" for _ in symbols)
            sql = f"SELECT date, symbol, open, high, low, close, volume FROM ohlcv WHERE symbol IN ({placeholders}) ORDER BY date, symbol"
            return pd.read_sql_query(sql, self._conn, params=symbols)
        return pd.read_sql_query(
            "SELECT date, symbol, open, high, low, close, volume FROM ohlcv ORDER BY date, symbol",
            self._conn,
        )

    def load_news(self) -> pd.DataFrame:
        """Query all news headlines ordered by date."""
        return pd.read_sql_query("SELECT date, symbol, headline FROM news ORDER BY date, symbol", self._conn)

    def log_backtest_run(self, factor_name: str, sharpe: float, cagr: float, max_drawdown: float, cost_bps: float) -> None:
        """Record a backtest execution into the audit table."""
        self._conn.execute(
            "INSERT INTO backtest_runs (created_at, factor_name, sharpe, cagr, max_drawdown, cost_bps) VALUES (datetime('now'), ?, ?, ?, ?, ?)",
            (factor_name, float(sharpe), float(cagr), float(max_drawdown), float(cost_bps)),
        )
        self._conn.commit()

    def get_recent_runs(self, limit: int = 10) -> List[Tuple]:
        """Return recent backtest audit records."""
        cur = self._conn.execute(
            "SELECT created_at, factor_name, sharpe, cagr, max_drawdown, cost_bps FROM backtest_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return cur.fetchall()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
