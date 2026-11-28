"""Production monitoring: pipeline latency, factor coverage, and distribution drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class SystemMonitor:
    """In-memory telemetry collector for factor pipelines and API endpoints."""

    request_counts: Dict[str, int] = field(default_factory=dict)
    latencies_ms: Dict[str, List[float]] = field(default_factory=dict)
    error_count: int = 0
    latest_factor_health: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def record_request(self, endpoint: str, latency_ms: float, ok: bool = True) -> None:
        """Record API endpoint latency and error status."""
        self.request_counts[endpoint] = self.request_counts.get(endpoint, 0) + 1
        self.latencies_ms.setdefault(endpoint, []).append(round(float(latency_ms), 3))
        if not ok:
            self.error_count += 1

    def check_factor_health(self, factor_wide: pd.DataFrame, factor_name: str) -> Dict[str, float]:
        """Compute coverage ratio and recent-vs-baseline mean drift for a factor."""
        if factor_wide.empty:
            health = {"coverage_pct": 0.0, "drift_z": 0.0}
            self.latest_factor_health[factor_name] = health
            return health

        active = factor_wide.dropna(how="all")
        coverage = float(active.notna().mean().mean() * 100.0) if not active.empty else 0.0

        drift_z = 0.0
        if len(active) >= 40:
            base = active.iloc[:-20].to_numpy(dtype=float)
            recent = active.iloc[-20:].to_numpy(dtype=float)
            base_valid = base[~np.isnan(base)]
            rec_valid = recent[~np.isnan(recent)]
            if len(base_valid) > 0 and len(rec_valid) > 0:
                base_std = float(np.std(base_valid)) or 1.0
                drift_z = abs(float(np.mean(rec_valid)) - float(np.mean(base_valid))) / base_std

        health = {
            "coverage_pct": round(coverage, 2),
            "drift_z": round(float(drift_z), 4),
        }
        self.latest_factor_health[factor_name] = health
        return health

    def snapshot(self) -> Dict:
        """Return aggregated telemetry snapshot for /metrics."""
        avg_latency = {
            ep: round(float(np.mean(vals)), 3)
            for ep, vals in self.latencies_ms.items()
            if vals
        }
        return {
            "total_requests": sum(self.request_counts.values()),
            "error_count": self.error_count,
            "requests_by_endpoint": dict(self.request_counts),
            "avg_latency_ms": avg_latency,
            "factor_health": dict(self.latest_factor_health),
        }
