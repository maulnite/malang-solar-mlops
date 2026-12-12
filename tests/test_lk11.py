"""Simple static contract tests; Docker acceptance still requires actual services."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_has_all_operational_panels():
    d = json.loads(
        (ROOT / "monitoring/grafana/dashboards/lk11_solar_observability.json").read_text(
            encoding="utf-8"
        )
    )
    names = [p["title"].lower() for p in d["panels"]]
    assert any("latency" in n for n in names)
    assert any("requests per second" in n for n in names)
    assert any("memory" in n for n in names)
    assert any("cpu" in n for n in names)
    assert any("residual" in n for n in names)


def test_proxy_exposes_metrics_and_preserves_mlflow_endpoint():
    s = (ROOT / "src/monitoring/lk11_metrics_proxy.py").read_text(encoding="utf-8")
    assert '@app.get("/metrics")' in s
    assert '@app.post("/invocations")' in s
    # Compare without whitespace so the check survives code formatting.
    assert '"-m","mlflow","models","serve"' in "".join(s.split())


def test_prometheus_uses_scaled_service_dns():
    s = (ROOT / "monitoring/prometheus.yml").read_text(encoding="utf-8")
    assert "names: ['model-serving']" in s
    assert "type: A" in s
    assert "port: 8080" in s
