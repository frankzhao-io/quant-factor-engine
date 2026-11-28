from fastapi.testclient import TestClient

from quant_factor_engine.api import create_app


def test_api_end_to_end_and_monitoring():
    app = create_app(db_path=":memory:", seed=42)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["assets"] == 20

    factors = client.get("/api/factors")
    assert factors.status_code == 200
    assert len(factors.json()["factors"]) >= 5

    ev = client.post("/api/evaluate", json={"factor_name": "composite_alpha", "horizon": 1})
    assert ev.status_code == 200
    assert ev.json()["n_days"] >= 200

    bt = client.post("/api/backtest", json={"factor_name": "composite_alpha", "top_k": 5, "cost_bps": 10.0})
    assert bt.status_code == 200
    assert len(bt.json()["equity_curve"]) >= 200
    assert len(bt.json()["holdings"]) == 10

    cmp = client.get("/api/compare")
    assert cmp.status_code == 200
    assert len(cmp.json()["comparison"]) == 5

    sent = client.post("/api/sentiment", json={"headlines": ["NVDA beats earnings as demand surges"]})
    assert sent.status_code == 200
    assert sent.json()["results"][0]["score"] > 0

    m = client.get("/metrics")
    assert m.status_code == 200
    data = m.json()
    assert data["total_requests"] == 4
    assert data["error_count"] == 0
    assert len(data["recent_backtests"]) == 1
