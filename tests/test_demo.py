"""The browser demo must give the same answers as the Python pipeline."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from src.model.train import FEATURE_COLUMNS
from src.serving.lk09_features import make_feature_row
from tools.export_demo_model import pack_forest

DEMO = (Path(__file__).resolve().parents[1] / "demo" / "forecast.js").as_uri()
RUN = pd.Timestamp("2026-12-30T18:00", tz="UTC")  # Crosses midnight and New Year in WIB.

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def node(body, **data):
    script = f"import * as demo from {json.dumps(DEMO)}; import {{ readFileSync }} from 'node:fs';"
    script += f"const input = JSON.parse(readFileSync(0)); {body}"
    command = ["node", "--input-type=module", "-e", script]
    result = subprocess.run(command, input=json.dumps(data).encode(), capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout)


def hourly():
    rng = np.random.default_rng(0)
    names = "temperature_2m relative_humidity_2m precipitation cloud_cover pressure_msl"
    names += " wind_speed_10m wind_direction_10m shortwave_radiation"
    data = {name: rng.uniform(0, 100, 25).round(1).tolist() for name in names.split()}
    time = pd.date_range(RUN, periods=25, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    return {"time": time, **data, "is_day": [int(i % 2) for i in range(25)]}


def test_features_match_the_serving_api():
    rows = node(
        "console.log(JSON.stringify(demo.buildRows(input.hourly, input.run)))",
        hourly=hourly(),
        run=RUN.timestamp() * 1000,
    )
    assert [row["lead_time_hour"] for row in rows] == list(range(1, 25))
    for row in rows:
        valid = pd.Timestamp(row["time"], unit="ms", tz="UTC").to_pydatetime()
        expected = make_feature_row({**row, "valid_time_utc": valid})
        for name in FEATURE_COLUMNS:
            assert row[name] == pytest.approx(expected[name], abs=1e-12), name


def test_forest_matches_scikit_learn(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.uniform(-1000, 1000, (600, len(FEATURE_COLUMNS)))
    model = RandomForestRegressor(20, random_state=1).fit(X, X[:, 0] + 50 * np.sin(X[:, 1]))
    path = tmp_path / "model.bin"
    path.write_bytes(pack_forest(model))
    body = """const file = readFileSync(input.path);
    const forest = demo.parseForest(file.buffer.slice(file.byteOffset, file.byteOffset + file.length));
    console.log(JSON.stringify(input.X.map((row) => demo.predict(forest, row))))"""
    np.testing.assert_allclose(
        node(body, path=str(path), X=X.tolist()), model.predict(X), atol=1e-3
    )


def test_correction_is_never_negative_and_leaves_nights_unchanged():
    body = """const one = { sizes: [1], number: [-20], right: [0], feature: [-1] };
    const rows = [[10, 1], [50, 1], [10, 0]].map(([raw_ghi_forecast, is_day]) => ({ raw_ghi_forecast, is_day }));
    console.log(JSON.stringify(demo.correct(one, ["raw_ghi_forecast"], rows).map((r) => r.corrected)))"""
    assert node(body) == [0, 30, 10]


def test_hours_that_have_passed_are_left_out():
    body = "console.log(JSON.stringify(demo.upcoming([1, 2, 3].map((time) => ({ time })), 2)))"
    assert node(body) == [{"time": 3}]


def test_unpublished_run_falls_back_to_the_previous_one():
    body = """const tried = [];
    const fetcher = async (run) => { tried.push(run); return tried.length > 1 ? input.hourly : null; };
    const { run } = await demo.latestForecast(input.now, fetcher);
    console.log(JSON.stringify({ run, tried }))"""
    result = node(body, hourly=hourly(), now=(RUN + pd.Timedelta(hours=11)).timestamp() * 1000)
    assert result["run"] == RUN.timestamp() * 1000
    assert result["tried"] == [(RUN + pd.Timedelta(hours=6)).timestamp() * 1000, result["run"]]
