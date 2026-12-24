"""Backfill and holdout logic, tested without API access."""

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "model"))

from backfill_history import merge_history, read_cache, run_times, run_to_frame  # noqa: E402
from holdout_backtest import split  # noqa: E402

SAMPLE = Path("data/raw/sample/ecmwf_ifs_sample.csv")


def cached_run(run="2026-06-01T00:00", null_at=None):
    times = pd.date_range(run, periods=8, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    names = "temperature_2m precipitation pressure_msl wind_speed_10m shortwave_radiation".split()
    hourly = {name: [None] + [10.0] * 7 for name in names}
    for name in ("relative_humidity_2m", "cloud_cover", "wind_direction_10m", "is_day"):
        hourly[name] = [1] * 8
    if null_at is not None:
        hourly["cloud_cover"][null_at] = None
    return {
        "run": run,
        "latitude": -7.98,
        "longitude": 112.6,
        "elevation": 460.0,
        "fetched_at_utc": "2026-12-23T00:00:00+00:00",
        "hourly": {"time": times, **hourly},
    }


def test_run_times_cover_four_cycles_per_day():
    runs = run_times(date(2026, 6, 1), date(2026, 6, 2))
    assert len(runs) == 8
    assert (runs[0], runs[-1]) == ("2026-06-01T00:00", "2026-06-02T18:00")


def test_backfilled_run_matches_the_ingestion_schema():
    sample, frame = pd.read_csv(SAMPLE), run_to_frame(cached_run())
    assert set(frame.columns) == set(sample.columns)
    assert frame["lead_time_hour"].tolist() == [1, 2, 3, 4, 5, 6]
    assert frame["valid_time_wib"].iloc[0] == "2026-06-01T08:00:00+0700"


def test_hours_with_null_values_are_dropped():
    assert run_to_frame(cached_run(null_at=3))["lead_time_hour"].tolist() == [1, 2, 4, 5, 6]


def test_merge_is_append_only():
    history = pd.read_csv(SAMPLE)
    changed = history.assign(raw_ghi_forecast=-1.0)
    merged = merge_history(history, pd.concat([changed, run_to_frame(cached_run())]))
    assert len(merged) == 12
    assert (merged["raw_ghi_forecast"] >= 0).all()
    with pytest.raises(ValueError, match="schemas differ"):
        merge_history(history, changed.drop(columns="latitude"))


def test_cache_ignores_a_line_cut_off_by_an_interruption(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps({"run": "a", "missing": True}) + '\n{"run": "b", "hou')
    assert list(read_cache(path)) == ["a"]


def test_holdout_year_never_overlaps_training():
    run = pd.date_range("2025-01-01", "2026-03-01", freq="6h", tz="UTC")
    df = pd.DataFrame({"run_time_utc": run, "valid_time_utc": run + pd.Timedelta(hours=6)})
    train, validation, refit, test = split(df)
    assert train["valid_time_utc"].max() < validation["run_time_utc"].min()
    assert refit["valid_time_utc"].max() < test["run_time_utc"].min()
    assert len(train) and len(validation) and len(test)
