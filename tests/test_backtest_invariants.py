import numpy as np
import pandas as pd
import pytest

from quant_factor_engine.backtest import build_target_weights, run_backtest
from quant_factor_engine.data import generate_synthetic_market
from quant_factor_engine.factors import compute_factor_panels


def test_zero_lookahead_bias_invariant():
    """Mutating future prices/news after cutoff date MUST NOT alter weights <= cutoff."""
    ds = generate_synthetic_market(seed=42, n_days=120)
    cutoff = sorted(ds.prices["date"].unique())[80]

    # Corrupted future dataset: extreme price spikes & inverted news after cutoff
    prices_mut = ds.prices.copy()
    future_mask = prices_mut["date"] > cutoff
    prices_mut.loc[future_mask, "close"] = prices_mut.loc[future_mask, "close"] * 3.5

    news_mut = ds.news.copy()
    news_mut.loc[news_mut["date"] > cutoff, "headline"] = "NVDA misses earnings and faces probe"

    p_orig = compute_factor_panels(ds.prices, ds.news)
    p_mut = compute_factor_panels(prices_mut, news_mut)

    bt_orig = run_backtest(p_orig["composite_alpha"], p_orig["close"], top_k=5, cost_bps=10.0)
    bt_mut = run_backtest(p_mut["composite_alpha"], p_mut["close"], top_k=5, cost_bps=10.0)

    w_orig_pre = bt_orig.weights_history.loc[:cutoff]
    w_mut_pre = bt_mut.weights_history.loc[:cutoff]
    pd.testing.assert_frame_equal(w_orig_pre, w_mut_pre)


def test_transaction_cost_monotonicity():
    """Higher transaction costs must strictly reduce final equity when turnover > 0."""
    ds = generate_synthetic_market(seed=42, n_days=160)
    panels = compute_factor_panels(ds.prices, ds.news)

    bt_zero = run_backtest(panels["composite_alpha"], panels["close"], top_k=5, cost_bps=0.0)
    bt_high = run_backtest(panels["composite_alpha"], panels["close"], top_k=5, cost_bps=25.0)

    assert bt_zero.avg_turnover > 0.0
    assert bt_zero.total_return > bt_high.total_return


def test_inverse_vol_zero_lookahead_and_leg_normalization():
    """Inverse-vol weighting must be strictly causal and normalize each leg to +-0.5 (or +1.0)."""
    ds = generate_synthetic_market(seed=42, n_days=120)
    cutoff = sorted(ds.prices["date"].unique())[80]

    prices_mut = ds.prices.copy()
    future_mask = prices_mut["date"] > cutoff
    prices_mut.loc[future_mask, "close"] = prices_mut.loc[future_mask, "close"] * 3.5

    news_mut = ds.news.copy()
    news_mut.loc[news_mut["date"] > cutoff, "headline"] = "NVDA misses earnings and faces probe"

    p_orig = compute_factor_panels(ds.prices, ds.news)
    p_mut = compute_factor_panels(prices_mut, news_mut)

    bt_orig = run_backtest(
        p_orig["composite_alpha"], p_orig["close"], top_k=5, cost_bps=10.0, weighting="inverse_vol"
    )
    bt_mut = run_backtest(
        p_mut["composite_alpha"], p_mut["close"], top_k=5, cost_bps=10.0, weighting="inverse_vol"
    )

    pd.testing.assert_frame_equal(bt_orig.weights_history.loc[:cutoff], bt_mut.weights_history.loc[:cutoff])

    # Leg normalization on active rows
    w = bt_orig.weights_history
    active = w.abs().sum(axis=1) > 0
    assert active.any()
    last_w = w.loc[active].iloc[-1]
    assert np.isclose(last_w[last_w > 0].sum(), 0.5, atol=1e-9)
    assert np.isclose(last_w[last_w < 0].sum(), -0.5, atol=1e-9)

    # Long-only inverse_vol sums to 1.0
    w_long = build_target_weights(
        p_orig["composite_alpha"],
        top_k=5,
        long_short=False,
        weighting="inverse_vol",
        close_wide=p_orig["close"],
    )
    last_long = w_long.loc[w_long.sum(axis=1) > 0].iloc[-1]
    assert np.isclose(last_long.sum(), 1.0, atol=1e-9)


def test_inverse_vol_validation_errors():
    ds = generate_synthetic_market(seed=7, n_days=60)
    panels = compute_factor_panels(ds.prices, ds.news)

    with pytest.raises(ValueError, match="close_wide is required"):
        build_target_weights(panels["composite_alpha"], weighting="inverse_vol")

    with pytest.raises(ValueError, match="Unsupported weighting"):
        build_target_weights(panels["composite_alpha"], weighting="bad_mode")
