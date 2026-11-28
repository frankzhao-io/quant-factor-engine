"""Causal alpha factor generation and cross-sectional normalization."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .sentiment import LexiconSentimentScorer

FACTOR_CATALOG: Dict[str, str] = {
    "composite_alpha": "Z-scored blend of volatility-adjusted momentum, sentiment EMA, and 5d reversal",
    "sentiment_ema": "3-day causal EMA of daily financial news sentiment scores",
    "vol_adj_mom": "20-day price momentum divided by 20-day realized return volatility",
    "mom_20d": "20-day causal price momentum (close_t / close_{t-20} - 1)",
    "rev_5d": "5-day short-term mean-reversion signal (-1 * 5-day return)",
}


def cross_sectional_zscore(wide_df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Winsorize and standardize each date row cross-sectionally across assets."""
    row_mean = wide_df.mean(axis=1)
    row_std = wide_df.std(axis=1).replace(0.0, np.nan)
    z = wide_df.sub(row_mean, axis=0).div(row_std, axis=0)
    return z.clip(lower=-clip, upper=clip)


def compute_factor_panels(
    prices_df: pd.DataFrame,
    news_df: pd.DataFrame,
    scorer: Optional[LexiconSentimentScorer] = None,
) -> Dict[str, pd.DataFrame]:
    """Compute strictly causal (date x symbol) factor panels from OHLCV and news."""
    scorer = scorer or LexiconSentimentScorer()

    close_wide = prices_df.pivot(index="date", columns="symbol", values="close").sort_index()
    daily_ret = close_wide.pct_change()

    # 1. 20-day momentum & 5-day reversal (strictly causal backward windows)
    mom_20d_raw = close_wide.pct_change(20)
    rev_5d_raw = -close_wide.pct_change(5)

    # 2. Volatility-adjusted momentum
    vol_20d = daily_ret.rolling(20).std().replace(0.0, np.nan)
    vol_adj_mom_raw = mom_20d_raw / vol_20d

    # 3. Daily sentiment EMA (3-day causal exponential decay, zero-filled on no-news days)
    sent_panel = pd.DataFrame(0.0, index=close_wide.index, columns=close_wide.columns)
    if news_df is not None and not news_df.empty:
        scored_news = scorer.score_dataframe(news_df)
        pivoted = scored_news.pivot(index="date", columns="symbol", values="sentiment_score")
        sent_panel = pivoted.reindex(index=close_wide.index, columns=close_wide.columns).fillna(0.0)
    sentiment_ema_raw = sent_panel.ewm(span=3, adjust=False).mean()

    mom_20d = cross_sectional_zscore(mom_20d_raw)
    rev_5d = cross_sectional_zscore(rev_5d_raw)
    vol_adj_mom = cross_sectional_zscore(vol_adj_mom_raw)
    sentiment_ema = cross_sectional_zscore(sentiment_ema_raw)

    # 4. Composite alpha: combine vol-adj momentum, sentiment EMA, and light reversal
    composite_raw = (
        0.45 * vol_adj_mom.fillna(0.0)
        + 0.45 * sentiment_ema.fillna(0.0)
        + 0.10 * rev_5d.fillna(0.0)
    )
    # Preserve warmup NaNs before day 20 so evaluation/backtest align cleanly
    warmup_mask = vol_adj_mom.isna()
    composite_alpha = cross_sectional_zscore(composite_raw.mask(warmup_mask))

    return {
        "close": close_wide,
        "composite_alpha": composite_alpha,
        "sentiment_ema": sentiment_ema,
        "vol_adj_mom": vol_adj_mom,
        "mom_20d": mom_20d,
        "rev_5d": rev_5d,
    }


def list_factors() -> List[Dict[str, str]]:
    """Return metadata for all registered alpha factors."""
    return [{"name": k, "description": v} for k, v in FACTOR_CATALOG.items()]


def blend_factors(
    panels: Dict[str, pd.DataFrame],
    w_mom: float = 0.0,
    w_vol_mom: float = 0.45,
    w_rev: float = 0.10,
    w_sent: float = 0.45,
) -> pd.DataFrame:
    """Linearly blend normalized causal factor panels and re-standardize cross-sectionally."""
    total_w = abs(w_mom) + abs(w_vol_mom) + abs(w_rev) + abs(w_sent)
    if total_w < 1e-9:
        w_vol_mom, w_sent = 0.5, 0.5

    raw = (
        w_mom * panels["mom_20d"].fillna(0.0)
        + w_vol_mom * panels["vol_adj_mom"].fillna(0.0)
        + w_rev * panels["rev_5d"].fillna(0.0)
        + w_sent * panels["sentiment_ema"].fillna(0.0)
    )
    warmup_mask = panels["vol_adj_mom"].isna()
    return cross_sectional_zscore(raw.mask(warmup_mask))
