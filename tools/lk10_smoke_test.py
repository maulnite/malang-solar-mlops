"""LK-10: real MLflow Models /invocations test, local or each Docker replica.

Examples:
    python tools/lk10_smoke_test.py --url http://127.0.0.1:5001
    python tools/lk10_smoke_test.py --replicas 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.serving.lk09_features import make_feature_row  # noqa: E402 (needs sys.path above)

FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "pressure_msl",
    "wind_speed_10m",
    "raw_ghi_forecast",
    "lead_time_hour",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "wind_dir_sin",
    "wind_dir_cos",
]


def build_request_from_fixture(
    path: Path = ROOT / "data/fixtures/lk08_ecmwf_history_v2.csv",
) -> tuple[dict, float]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        row = next(x for x in csv.DictReader(file) if float(x["raw_ghi_forecast"]) > 0)
    values = {key: row[key] for key in row}
    features = make_feature_row(values)
    # The MLflow Python-function model accepts exactly 14 engineered numeric features.
    request = {
        "dataframe_split": {
            "columns": FEATURE_COLUMNS,
            "data": [[float(features[column]) for column in FEATURE_COLUMNS]],
        }
    }
    return request, float(row["raw_ghi_forecast"])


def parse_prediction(response: dict) -> float:
    predictions = response.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise ValueError(f"Expected one prediction; received: {response}")
    value = predictions[0]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    residual = float(value)
    if not math.isfinite(residual):
        raise ValueError("Non-finite predicted residual")
    return residual


def invoke(url: str, payload: dict, raw: float) -> float:
    endpoint = url.rstrip("/") + "/invocations"
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.load(response)
    residual = parse_prediction(result)
    corrected = max(0.0, raw + residual)
    print(
        json.dumps(
            {
                "endpoint": endpoint,
                "raw_ghi_forecast_w_m2": raw,
                "predicted_residual_w_m2": residual,
                "corrected_ghi_w_m2": corrected,
                "mlflow_response": result,
                "status": "PASS",
            },
            indent=2,
        )
    )
    return residual


def replica_host_url(index: int) -> str:
    output = subprocess.check_output(
        ["docker", "compose", "port", f"--index={index}", "model-serving", "8080"],
        cwd=ROOT,
        text=True,
    ).strip()
    port = int(output.rsplit(":", maxsplit=1)[1])
    return f"http://127.0.0.1:{port}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--url", default=None, help="Example http://127.0.0.1:5001")
    group.add_argument(
        "--replicas", type=int, help="Discover all dynamically published Compose replica ports"
    )
    args = parser.parse_args()
    payload, raw = build_request_from_fixture()
    print("LK10 REQUEST (model features):")
    print(json.dumps(payload, indent=2))
    urls = (
        [replica_host_url(i) for i in range(1, args.replicas + 1)]
        if args.replicas is not None
        else [args.url or "http://127.0.0.1:5001"]
    )
    residuals = []
    for index, url in enumerate(urls, 1):
        print(f"=== LK10 ENDPOINT {index}/{len(urls)}: {url} ===")
        residuals.append(invoke(url, payload, raw))
    if len(residuals) > 1 and any(
        not math.isclose(v, residuals[0], abs_tol=1e-8, rel_tol=1e-8) for v in residuals[1:]
    ):
        raise SystemExit("Replica residuals differ; check built image and model versions")
    print(f"LK10 MLFLOW MODEL SERVING: PASS ({len(urls)} endpoint(s))")


if __name__ == "__main__":
    main()
