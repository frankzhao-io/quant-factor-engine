# quant-factor-engine

Production-style **Market Sentiment, Alpha Factor Evaluation & Zero Look-Ahead Backtesting Engine** built with Python, Pandas, NumPy, SQLite, FastAPI, and Pytest.

## Key Capabilities

- **Market Sentiment NLP (`sentiment.py`)**: Structured financial headline scorer with negation-window handling, intensifier weighting, and event-type classification (`earnings`, `guidance`, `regulatory`, `corporate_action`), designed behind a `SentimentScorer` protocol for drop-in LLM/FinBERT integration.
- **Causal Alpha Factors (`factors.py`)**: Strictly backward-looking factor panels (`composite_alpha`, `sentiment_ema`, `vol_adj_mom`, `mom_20d`, `rev_5d`) with cross-sectional z-score normalization and `±3σ` winsorization.
- **Statistical Factor Evaluation (`evaluator.py`)**: Computes daily cross-sectional **IC (Pearson)**, **RankIC (Spearman)**, **ICIR**, **t-stat**, **5-Quantile Portfolio Returns (bps)**, **Long-Short Spread**, and **Horizon Decay** (`1d/3d/5d/10d`).
- **Zero Look-Ahead Backtester (`backtest.py`)**: Enforces `weights_t` executed on `return_{t+1}` with bps transaction costs (`commission + slippage`), reporting CAGR, Sharpe, Sortino, Max Drawdown, Calmar, and Turnover.
- **Production API, SQLite Store & Telemetry (`api.py`, `data.py`, `monitor.py`, `dashboard/index.html`)**: FastAPI service with `/health`, `/metrics` (endpoint latency, factor coverage, distribution drift), SQLite persistence/audit log, and a live HTML/Canvas dashboard (`EN / 繁中`).

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
uvicorn quant_factor_engine.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000` for the interactive dashboard, or `http://127.0.0.1:8000/docs` for the OpenAPI docs.
