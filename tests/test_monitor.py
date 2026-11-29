import numpy as np
import pandas as pd

from quant_factor_engine.monitor import SystemMonitor


def test_monitor_bounded_latencies_and_percentiles():
    mon = SystemMonitor()
    for val in range(1, 251):
        mon.record_request("/api/test", float(val), ok=True)

    assert len(mon.latencies_ms["/api/test"]) == 200
    assert list(mon.latencies_ms["/api/test"])[0] == 51.0
    assert list(mon.latencies_ms["/api/test"])[-1] == 250.0

    snap = mon.snapshot()
    expected_window = np.arange(51.0, 251.0)
    assert snap["total_requests"] == 250
    assert snap["p50_latency_ms"]["/api/test"] == round(float(np.percentile(expected_window, 50)), 3)
    assert snap["p95_latency_ms"]["/api/test"] == round(float(np.percentile(expected_window, 95)), 3)


def test_monitor_check_factor_health():
    mon = SystemMonitor()
    empty_health = mon.check_factor_health(pd.DataFrame(), "empty_factor")
    assert empty_health == {"coverage_pct": 0.0, "drift_z": 0.0}

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    rng = np.random.default_rng(42)
    data = rng.normal(0.0, 1.0, size=(60, 5))
    data[-20:, :] += 3.0
    panel = pd.DataFrame(data, index=dates, columns=["A", "B", "C", "D", "E"])

    health = mon.check_factor_health(panel, "shifted_factor")
    assert health["coverage_pct"] == 100.0
    assert health["drift_z"] > 2.0
    assert "shifted_factor" in mon.latest_factor_health
