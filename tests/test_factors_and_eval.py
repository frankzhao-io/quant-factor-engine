import numpy as np
import pytest

from quant_factor_engine.data import generate_synthetic_market
from quant_factor_engine.evaluator import FactorEvalReport, evaluate_factor, split_oos_evaluation
from quant_factor_engine.factors import compute_factor_panels


def test_cross_sectional_zscore_properties():
    ds = generate_synthetic_market(seed=7, n_days=120)
    panels = compute_factor_panels(ds.prices, ds.news)
    comp = panels["composite_alpha"].dropna(how="all")

    assert len(comp) > 80
    # Cross-sectional mean should be ~0 and values clipped within [-3, 3]
    row_means = comp.mean(axis=1).abs()
    assert float(row_means.max()) < 0.25
    assert float(comp.max().max()) <= 3.0 + 1e-9
    assert float(comp.min().min()) >= -3.0 - 1e-9


def test_factor_evaluation_outputs_ic_and_quantiles():
    ds = generate_synthetic_market(seed=42, n_days=252)
    panels = compute_factor_panels(ds.prices, ds.news)
    report = evaluate_factor(panels["composite_alpha"], panels["close"], horizon=1, n_quantiles=5)

    assert report.n_days >= 200
    assert len(report.quantile_returns_bps) == 5
    assert len(report.decay) == 4
    assert not np.isnan(report.mean_ic)
    assert not np.isnan(report.mean_rank_ic)
    assert report.mean_rank_ic > 0.0


def test_split_oos_evaluation():
    ds = generate_synthetic_market(seed=42, n_days=252)
    panels = compute_factor_panels(ds.prices, ds.news)
    res = split_oos_evaluation(
        panels["composite_alpha"],
        panels["close"],
        factor_name="composite_alpha",
        split_ratio=0.7,
    )

    assert set(res.keys()) == {"in_sample", "out_of_sample"}
    is_rep = res["in_sample"]
    oos_rep = res["out_of_sample"]
    assert isinstance(is_rep, FactorEvalReport)
    assert isinstance(oos_rep, FactorEvalReport)
    assert is_rep.n_days >= 120
    assert oos_rep.n_days >= 50

    is_dates = [r["date"] for r in is_rep.ic_series]
    oos_dates = [r["date"] for r in oos_rep.ic_series]
    assert max(is_dates) < min(oos_dates)

    with pytest.raises(ValueError, match="split_ratio"):
        split_oos_evaluation(panels["composite_alpha"], panels["close"], split_ratio=1.0)
