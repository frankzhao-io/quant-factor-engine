# quant-factor-engine

[![CI](https://github.com/frankzhao-io/quant-factor-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/frankzhao-io/quant-factor-engine/actions/workflows/ci.yml)

Production-style **Market Sentiment, Alpha Factor Evaluation & Zero Look-Ahead Backtesting Engine** built with Python, Pandas, NumPy, SQLite, FastAPI, and Pytest.

## Key Capabilities

- **Market Sentiment NLP (`sentiment.py`)**: Structured financial headline scorer with negation-window handling, intensifier weighting, and event-type classification (`earnings`, `guidance`, `regulatory`, `corporate_action`), designed behind a `SentimentScorer` protocol for drop-in LLM/FinBERT integration.
- **Causal Alpha Factors & Custom Blender (`factors.py`)**: Strictly backward-looking factor panels (`composite_alpha`, `sentiment_ema`, `vol_adj_mom`, `mom_20d`, `rev_5d`) with cross-sectional z-score normalization (`±3σ` winsorization) and live custom weight blending (`POST /api/blend`).
- **Statistical Factor Evaluation & IS/OOS Split (`evaluator.py`)**: Computes daily cross-sectional **IC (Pearson)**, **RankIC (Spearman)**, **ICIR**, **t-stat**, **5-Quantile Portfolio Returns (bps)**, **Long-Short Spread**, **Horizon Decay** (`1d/3d/5d/10d`), and **70/30 In-Sample vs Out-of-Sample** validation (`split_oos_evaluation`).
- **Zero Look-Ahead Backtester (`backtest.py`)**: Enforces `weights_t` executed on `return_{t+1}` with `equal` or causal 20-day `inverse_vol` leg sizing and bps transaction costs (`commission + slippage`), reporting CAGR, Sharpe, Sortino, Max Drawdown, Calmar, and Turnover.
- **Production API, SQLite Store & Telemetry (`api.py`, `data.py`, `monitor.py`, `dashboard/index.html`)**: FastAPI service with `/health`, `/metrics` (`p50`/`p95` latency, factor coverage, distribution drift, recent runs), CSV market/news upload (`/api/upload-csv`), live news shock injection (`/api/inject-news`), and a HiDPI interactive dashboard (`EN / 繁中`, Light/Dark themes, interactive flowchart, inline `?` beginner tooltips, and CSV export).

## Quickstart

```bash
pip install -r requirements.txt
pytest -v
uvicorn quant_factor_engine.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000` for the interactive dashboard, or `http://127.0.0.1:8000/docs` for the OpenAPI docs. You can also test custom CSV uploads using `examples/sample_prices.csv`.

### Docker

```bash
docker build -t quant-factor-engine .
docker run -p 8000:8000 quant-factor-engine
```
