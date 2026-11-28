"""FastAPI production service for factor evaluation, backtesting, sentiment, and monitoring."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .backtest import run_backtest
from .data import MarketStore, generate_synthetic_market
from .evaluator import evaluate_factor
from .factors import FACTOR_CATALOG, compute_factor_panels, list_factors
from .monitor import SystemMonitor
from .sentiment import LexiconSentimentScorer


class EvaluateRequest(BaseModel):
    factor_name: str = "composite_alpha"
    horizon: int = Field(default=1, ge=1, le=20)
    n_quantiles: int = Field(default=5, ge=2, le=10)


class BacktestRequest(BaseModel):
    factor_name: str = "composite_alpha"
    top_k: int = Field(default=5, ge=1, le=10)
    cost_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    long_short: bool = True


class SentimentRequest(BaseModel):
    headlines: List[str] = Field(..., min_length=1, max_length=25)


def create_app(db_path: str = ":memory:", seed: int = 42) -> FastAPI:
    """Create and configure the Quant Factor Engine FastAPI application."""
    app = FastAPI(title="quant-factor-engine", version="0.1.0")

    store = MarketStore(db_path=db_path)
    dataset = generate_synthetic_market(seed=seed, n_days=252)
    store.save_dataset(dataset)

    scorer = LexiconSentimentScorer()
    prices_df = store.load_prices()
    news_df = store.load_news()
    panels = compute_factor_panels(prices_df, news_df, scorer=scorer)
    monitor = SystemMonitor()
    eval_cache = {}

    def get_cached_eval(fname: str, horizon: int = 1, n_quantiles: int = 5):
        key = (fname, horizon, n_quantiles)
        if key not in eval_cache:
            eval_cache[key] = evaluate_factor(
                panels[fname], panels["close"], factor_name=fname, horizon=horizon, n_quantiles=n_quantiles
            )
        return eval_cache[key]

    for fname in FACTOR_CATALOG:
        monitor.check_factor_health(panels[fname], fname)
        get_cached_eval(fname, 1, 5)

    dashboard_path = Path(__file__).resolve().parents[2] / "dashboard" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> str:
        if dashboard_path.exists():
            return dashboard_path.read_text(encoding="utf-8")
        return "<h1>quant-factor-engine API</h1><p>Visit /docs for OpenAPI.</p>"

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "assets": int(panels["close"].shape[1]),
            "trading_days": int(panels["close"].shape[0]),
            "news_events": int(len(news_df)),
        }

    @app.get("/metrics")
    def metrics() -> dict:
        snap = monitor.snapshot()
        snap["recent_backtests"] = [
            {
                "created_at": r[0],
                "factor_name": r[1],
                "sharpe": r[2],
                "cagr": r[3],
                "max_drawdown": r[4],
                "cost_bps": r[5],
            }
            for r in store.get_recent_runs(limit=5)
        ]
        return snap

    @app.get("/api/factors")
    def get_factors() -> dict:
        return {"factors": list_factors()}

    @app.get("/api/compare")
    def api_compare(top_k: int = 5, cost_bps: float = 10.0, long_short: bool = True) -> dict:
        t0 = time.perf_counter()
        rows = []
        for fname in FACTOR_CATALOG:
            ev = get_cached_eval(fname, 1, 5)
            bt = run_backtest(panels[fname], panels["close"], factor_name=fname, top_k=top_k, cost_bps=cost_bps, long_short=long_short)
            rows.append({
                "factor_name": fname,
                "mean_ic": ev.mean_ic,
                "mean_rank_ic": ev.mean_rank_ic,
                "icir": ev.icir,
                "t_stat": ev.t_stat,
                "long_short_bps": ev.long_short_bps,
                "sharpe": bt.sharpe,
                "cagr": bt.cagr,
                "max_drawdown": bt.max_drawdown,
                "avg_turnover": bt.avg_turnover,
            })

        recent_news_rows = []
        if not news_df.empty:
            tail_news = news_df.tail(8).iloc[::-1]
            for _, nr in tail_news.iterrows():
                sc = scorer.score_headline(nr["headline"])
                recent_news_rows.append({
                    "date": nr["date"],
                    "symbol": nr["symbol"],
                    "headline": nr["headline"],
                    "score": sc.score,
                    "event_type": sc.event_type,
                })

        monitor.record_request("/api/compare", (time.perf_counter() - t0) * 1000.0, ok=True)
        return {"comparison": rows, "recent_news": recent_news_rows}

    @app.post("/api/evaluate")
    def api_evaluate(req: EvaluateRequest) -> dict:
        t0 = time.perf_counter()
        if req.factor_name not in FACTOR_CATALOG:
            monitor.record_request("/api/evaluate", (time.perf_counter() - t0) * 1000.0, ok=False)
            raise HTTPException(status_code=404, detail=f"Unknown factor: {req.factor_name}")

        report = get_cached_eval(req.factor_name, req.horizon, req.n_quantiles)
        health_stats = monitor.check_factor_health(panels[req.factor_name], req.factor_name)
        monitor.record_request("/api/evaluate", (time.perf_counter() - t0) * 1000.0, ok=True)
        return {
            "factor_name": report.factor_name,
            "horizon": report.horizon,
            "n_days": report.n_days,
            "mean_ic": report.mean_ic,
            "mean_rank_ic": report.mean_rank_ic,
            "ic_std": report.ic_std,
            "icir": report.icir,
            "t_stat": report.t_stat,
            "positive_ic_ratio": report.positive_ic_ratio,
            "quantile_returns_bps": report.quantile_returns_bps,
            "long_short_bps": report.long_short_bps,
            "decay": report.decay,
            "ic_series": report.ic_series,
            "health": health_stats,
        }

    @app.post("/api/backtest")
    def api_backtest(req: BacktestRequest) -> dict:
        t0 = time.perf_counter()
        if req.factor_name not in FACTOR_CATALOG:
            monitor.record_request("/api/backtest", (time.perf_counter() - t0) * 1000.0, ok=False)
            raise HTTPException(status_code=404, detail=f"Unknown factor: {req.factor_name}")

        res = run_backtest(
            panels[req.factor_name],
            panels["close"],
            factor_name=req.factor_name,
            top_k=req.top_k,
            cost_bps=req.cost_bps,
            long_short=req.long_short,
        )
        store.log_backtest_run(res.factor_name, res.sharpe, res.cagr, res.max_drawdown, res.cost_bps)
        monitor.record_request("/api/backtest", (time.perf_counter() - t0) * 1000.0, ok=True)

        latest_w = res.weights_history.iloc[-1]
        latest_f = panels[req.factor_name].iloc[-1]
        holdings = [
            {
                "symbol": sym,
                "weight": round(float(w), 4),
                "z_score": round(float(latest_f.get(sym, 0.0)), 3),
            }
            for sym, w in latest_w.items()
            if abs(w) > 1e-6
        ]
        holdings.sort(key=lambda x: x["weight"], reverse=True)

        return {
            "factor_name": res.factor_name,
            "n_days": res.n_days,
            "total_return": res.total_return,
            "cagr": res.cagr,
            "ann_volatility": res.ann_volatility,
            "sharpe": res.sharpe,
            "sortino": res.sortino,
            "max_drawdown": res.max_drawdown,
            "calmar": res.calmar,
            "avg_turnover": res.avg_turnover,
            "cost_bps": res.cost_bps,
            "equity_curve": res.equity_curve,
            "holdings": holdings,
        }

    @app.post("/api/sentiment")
    def api_sentiment(req: SentimentRequest) -> dict:
        t0 = time.perf_counter()
        results = scorer.score_batch(req.headlines)
        monitor.record_request("/api/sentiment", (time.perf_counter() - t0) * 1000.0, ok=True)
        return {
            "results": [
                {
                    "headline": r.headline,
                    "score": r.score,
                    "confidence": r.confidence,
                    "event_type": r.event_type,
                    "matched_terms": r.matched_terms,
                }
                for r in results
            ]
        }

    return app


app = create_app()
