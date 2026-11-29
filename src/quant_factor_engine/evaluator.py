"""Cross-sectional alpha factor evaluation: IC, RankIC, Quantile returns & Decay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorEvalReport:
    """Statistical evaluation summary for an alpha factor."""

    factor_name: str
    horizon: int
    n_days: int
    mean_ic: float
    mean_rank_ic: float
    ic_std: float
    icir: float
    t_stat: float
    positive_ic_ratio: float
    quantile_returns_bps: List[float]
    long_short_bps: float
    decay: List[Dict[str, float]]
    ic_series: List[Dict[str, float]]


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation without external scipy dependency."""
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_factor(
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    factor_name: str = "composite_alpha",
    horizon: int = 1,
    n_quantiles: int = 5,
) -> FactorEvalReport:
    """Evaluate cross-sectional predictive power of a causal factor against future returns."""
    fwd_ret = close_wide.pct_change(horizon).shift(-horizon)

    common_dates = factor_wide.index.intersection(fwd_ret.index)
    ic_records: List[Dict] = []
    q_buckets: List[List[float]] = [[] for _ in range(n_quantiles)]

    for dt in common_dates:
        f_row = factor_wide.loc[dt]
        r_row = fwd_ret.loc[dt]
        valid = f_row.notna() & r_row.notna()
        if int(valid.sum()) < max(n_quantiles, 5):
            continue

        fv = f_row[valid].to_numpy(dtype=float)
        rv = r_row[valid].to_numpy(dtype=float)

        ic = _pearson_corr(fv, rv)
        ric = _spearman_corr(fv, rv)
        if np.isnan(ic) or np.isnan(ric):
            continue

        ic_records.append({"date": str(dt), "ic": round(ic, 5), "rank_ic": round(ric, 5)})

        # Quantile bucketing (Q1 = lowest factor, Q5 = highest factor)
        order = np.argsort(fv, kind="mergesort")
        splits = np.array_split(order, n_quantiles)
        for q_idx, idxs in enumerate(splits):
            if len(idxs) > 0:
                q_buckets[q_idx].append(float(np.mean(rv[idxs])))

    if not ic_records:
        return FactorEvalReport(
            factor_name=factor_name,
            horizon=horizon,
            n_days=0,
            mean_ic=0.0,
            mean_rank_ic=0.0,
            ic_std=0.0,
            icir=0.0,
            t_stat=0.0,
            positive_ic_ratio=0.0,
            quantile_returns_bps=[0.0] * n_quantiles,
            long_short_bps=0.0,
            decay=[],
            ic_series=[],
        )

    ics = np.array([r["ic"] for r in ic_records], dtype=float)
    rics = np.array([r["rank_ic"] for r in ic_records], dtype=float)

    mean_ic = float(np.mean(ics))
    mean_ric = float(np.mean(rics))
    ic_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = float(mean_ic / ic_std) if ic_std > 1e-12 else 0.0
    t_stat = float(mean_ic / (ic_std / np.sqrt(len(ics)))) if ic_std > 1e-12 else 0.0
    pos_ratio = float(np.mean(ics > 0.0))

    # Mean return per horizon day in basis points (1 bps = 0.01%)
    q_bps = [round(float(np.mean(b)) * 10000.0, 2) if b else 0.0 for b in q_buckets]
    ls_bps = round(q_bps[-1] - q_bps[0], 2)

    # Factor decay across 1d, 3d, 5d, 10d horizons
    decay: List[Dict[str, float]] = []
    for h in (1, 3, 5, 10):
        fwd_h = close_wide.pct_change(h).shift(-h)
        h_ics: List[float] = []
        for dt in common_dates:
            f_row = factor_wide.loc[dt]
            r_row = fwd_h.loc[dt]
            valid = f_row.notna() & r_row.notna()
            if int(valid.sum()) >= 5:
                c = _spearman_corr(f_row[valid].to_numpy(float), r_row[valid].to_numpy(float))
                if not np.isnan(c):
                    h_ics.append(c)
        decay.append({
            "horizon": h,
            "mean_rank_ic": round(float(np.mean(h_ics)), 5) if h_ics else 0.0,
        })

    return FactorEvalReport(
        factor_name=factor_name,
        horizon=horizon,
        n_days=len(ic_records),
        mean_ic=round(mean_ic, 5),
        mean_rank_ic=round(mean_ric, 5),
        ic_std=round(ic_std, 5),
        icir=round(icir, 4),
        t_stat=round(t_stat, 3),
        positive_ic_ratio=round(pos_ratio, 4),
        quantile_returns_bps=q_bps,
        long_short_bps=ls_bps,
        decay=decay,
        ic_series=ic_records,
    )


def split_oos_evaluation(
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    factor_name: str = "composite_alpha",
    split_ratio: float = 0.7,
    horizon: int = 1,
    n_quantiles: int = 5,
) -> Dict[str, FactorEvalReport]:
    """Evaluate a factor separately on chronological in-sample and out-of-sample splits."""
    if not 0.0 < split_ratio < 1.0:
        raise ValueError(f"split_ratio must be in (0, 1), got {split_ratio}")

    common_dates = factor_wide.index.intersection(close_wide.index)
    split_idx = int(len(common_dates) * split_ratio)
    is_dates = common_dates[:split_idx]
    oos_dates = common_dates[split_idx:]

    is_report = evaluate_factor(
        factor_wide.loc[is_dates],
        close_wide.loc[is_dates],
        factor_name=factor_name,
        horizon=horizon,
        n_quantiles=n_quantiles,
    )
    oos_report = evaluate_factor(
        factor_wide.loc[oos_dates],
        close_wide.loc[oos_dates],
        factor_name=factor_name,
        horizon=horizon,
        n_quantiles=n_quantiles,
    )
    return {"in_sample": is_report, "out_of_sample": oos_report}
