import pandas as pd

from quant_factor_engine.backtest import run_backtest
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
