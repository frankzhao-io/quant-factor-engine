import numpy as np

from quant_factor_engine.data import generate_synthetic_market
from quant_factor_engine.evaluator import evaluate_factor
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
