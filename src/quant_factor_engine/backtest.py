"""Zero look-ahead bias vectorized backtesting engine with transaction costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Performance metrics, equity curve, and causal weight history."""

    factor_name: str
    n_days: int
    total_return: float
    cagr: float
    ann_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    avg_turnover: float
    cost_bps: float
    equity_curve: List[Dict[str, float]]
    weights_history: pd.DataFrame


def _normalize_leg_weights(
    vols: Optional[np.ndarray],
    n_assets: int,
    target_gross: float,
    weighting: str,
) -> np.ndarray:
    """Compute normalized weights for one portfolio leg (equal or inverse-vol)."""
    if weighting == "equal" or vols is None:
        return np.full(n_assets, target_gross / n_assets, dtype=float)
    if not np.isfinite(vols).all():
        return np.full(n_assets, target_gross / n_assets, dtype=float)
    inv_vol = 1.0 / np.maximum(vols, 1e-6)
    inv_sum = float(inv_vol.sum())
    if inv_sum <= 1e-12 or not np.isfinite(inv_sum):
        return np.full(n_assets, target_gross / n_assets, dtype=float)
    return target_gross * (inv_vol / inv_sum)


def build_target_weights(
    factor_wide: pd.DataFrame,
    top_k: int = 5,
    long_short: bool = True,
    weighting: str = "equal",
    close_wide: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Convert causal factor scores at day t into portfolio weights for day t+1."""
    if weighting not in ("equal", "inverse_vol"):
        raise ValueError(f"Unsupported weighting mode: {weighting!r}. Expected 'equal' or 'inverse_vol'.")

    vol_arr: Optional[np.ndarray] = None
    if weighting == "inverse_vol":
        if close_wide is None:
            raise ValueError("close_wide is required when weighting='inverse_vol'.")
        # Strictly causal 20-day rolling volatility known at close of day t
        asset_ret = close_wide.pct_change()
        rolling_vol = asset_ret.rolling(window=20, min_periods=5).std(ddof=1)
        rolling_vol = rolling_vol.reindex(index=factor_wide.index, columns=factor_wide.columns)
        vol_arr = rolling_vol.to_numpy(dtype=float)

    arr = factor_wide.to_numpy(dtype=float)
    n_rows, n_cols = arr.shape
    w_arr = np.zeros((n_rows, n_cols), dtype=float)
    min_valid = top_k * 2 if long_short else top_k

    for r in range(n_rows):
        row = arr[r]
        valid_idx = np.flatnonzero(~np.isnan(row))
        if len(valid_idx) < min_valid:
            continue
        order = valid_idx[np.argsort(row[valid_idx], kind="mergesort")]
        longs = order[-top_k:]
        long_vols = vol_arr[r, longs] if vol_arr is not None else None
        if long_short:
            shorts = order[:top_k]
            short_vols = vol_arr[r, shorts] if vol_arr is not None else None
            w_arr[r, longs] = _normalize_leg_weights(long_vols, top_k, 0.5, weighting)
            w_arr[r, shorts] = _normalize_leg_weights(short_vols, top_k, -0.5, weighting)
        else:
            w_arr[r, longs] = _normalize_leg_weights(long_vols, top_k, 1.0, weighting)

    return pd.DataFrame(w_arr, index=factor_wide.index, columns=factor_wide.columns)


def run_backtest(
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    factor_name: str = "composite_alpha",
    top_k: int = 5,
    cost_bps: float = 10.0,
    long_short: bool = True,
    weighting: str = "equal",
) -> BacktestResult:
    """Execute strictly causal backtest: weights_t earn asset_return_{t+1}."""
    weights_t = build_target_weights(
        factor_wide,
        top_k=top_k,
        long_short=long_short,
        weighting=weighting,
        close_wide=close_wide,
    )
    asset_ret = close_wide.pct_change().fillna(0.0)

    # Shift weights by 1 day so signal at close of t only earns return on t+1 (zero look-ahead)
    held_weights = weights_t.shift(1).fillna(0.0)
    prev_held = held_weights.shift(1).fillna(0.0)
    turnover_series = (held_weights - prev_held).abs().sum(axis=1)

    gross_ret = (held_weights * asset_ret).sum(axis=1)
    cost_ret = turnover_series * (cost_bps * 1e-4)
    net_ret = gross_ret - cost_ret

    # Start curve from first active trading day (after warmup)
    bench_ret = asset_ret.mean(axis=1)
    active_mask = (held_weights.abs().sum(axis=1) > 0) | (turnover_series > 0)
    if active_mask.any():
        first_idx = active_mask.idxmax()
        net_ret = net_ret.loc[first_idx:]
        bench_ret = bench_ret.loc[first_idx:]
        turnover_series = turnover_series.loc[first_idx:]

    equity = (1.0 + net_ret).cumprod()
    bench_equity = (1.0 + bench_ret).cumprod()
    n_days = len(net_ret)
    total_return = float(equity.iloc[-1] - 1.0) if n_days > 0 else 0.0
    cagr = float((equity.iloc[-1] ** (252.0 / max(1, n_days))) - 1.0) if n_days > 0 else 0.0

    ann_vol = float(net_ret.std(ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    mean_ann = float(net_ret.mean() * 252.0) if n_days > 0 else 0.0
    sharpe = float(mean_ann / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = net_ret[net_ret < 0.0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 1 else 0.0
    sortino = float(mean_ann / downside_vol) if downside_vol > 1e-12 else 0.0

    running_peak = equity.cummax()
    drawdown = (equity / running_peak) - 1.0
    max_dd = float(drawdown.min()) if n_days > 0 else 0.0
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    curve = [
        {
            "date": str(dt),
            "equity": round(float(eq), 5),
            "benchmark": round(float(beq), 5),
            "drawdown": round(float(dd), 5),
            "daily_ret_bps": round(float(r) * 10000.0, 2),
        }
        for dt, eq, beq, dd, r in zip(equity.index, equity, bench_equity, drawdown, net_ret)
    ]

    return BacktestResult(
        factor_name=factor_name,
        n_days=n_days,
        total_return=round(total_return, 5),
        cagr=round(cagr, 5),
        ann_volatility=round(ann_vol, 5),
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        max_drawdown=round(max_dd, 5),
        calmar=round(calmar, 3),
        avg_turnover=round(float(turnover_series.mean()) if n_days > 0 else 0.0, 4),
        cost_bps=cost_bps,
        equity_curve=curve,
        weights_history=weights_t,
    )
