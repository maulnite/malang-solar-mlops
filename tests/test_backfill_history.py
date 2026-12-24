"""Backfill and holdout logic, tested without API access."""

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "model"))

import train  # noqa: E402
from backfill_history import (  # noqa: E402
    is_complete,
    merge_history,
    read_cache,
    run_times,
    run_to_frame,
)
from holdout_backtest import improvement_by_lead, split  # noqa: E402

SAMPLE = Path("data/raw/sample/ecmwf_ifs_sample.csv")


def cached_run(run="2026-06-01T00:00", null_at=None, hours=25):
    times = pd.date_range(run, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    names = "temperature_2m precipitation pressure_msl wind_speed_10m shortwave_radiation".split()
    hourly = {name: [None] + [10.0] * (hours - 1) for name in names}
    for name in ("relative_humidity_2m", "cloud_cover", "wind_direction_10m", "is_day"):
        hourly[name] = [1] * hours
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
    assert frame["lead_time_hour"].tolist() == list(range(1, 25))
    assert frame["valid_time_wib"].iloc[0] == "2026-06-01T08:00:00+0700"


def test_hours_with_null_values_are_dropped():
    leads = run_to_frame(cached_run(null_at=3))["lead_time_hour"].tolist()
    assert leads == [1, 2, *range(4, 25)]


def test_merge_is_append_only():
    history = pd.read_csv(SAMPLE)
    changed = history.assign(raw_ghi_forecast=-1.0)
    merged = merge_history(history, pd.concat([changed, run_to_frame(cached_run())]))
    assert len(merged) == 6 + 24
    assert (merged["raw_ghi_forecast"] >= 0).all()
    with pytest.raises(ValueError, match="schemas differ"):
        merge_history(history, changed.drop(columns="latitude"))


def test_cache_ignores_a_line_cut_off_by_an_interruption(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps({"run": "a", "missing": True}) + '\n{"run": "b", "hou')
    assert list(read_cache(path)) == ["a"]


def test_runs_cached_with_a_shorter_range_are_downloaded_again():
    assert is_complete(cached_run())
    assert is_complete({"run": "a", "missing": True})
    assert not is_complete(cached_run(hours=13))


def test_training_hours_inside_the_validation_period_are_dropped(tmp_path, monkeypatch):
    runs = pd.date_range("2026-06-01", periods=20, freq="6h", tz="UTC")
    rows = [(run, run + pd.Timedelta(hours=lead), lead) for run in runs for lead in range(1, 25)]
    df = pd.DataFrame(rows, columns=["run_time_utc", "valid_time_utc", "lead_time_hour"])
    for name in {*train.FEATURE_COLUMNS, "actual_ghi", "residual", "is_day"} - {*df.columns}:
        df[name] = 1.0
    df["source_model"] = "ecmwf_ifs"
    path = tmp_path / "labeled.parquet"
    df.to_parquet(path)
    monkeypatch.setattr(train, "DATA_PATH", path)
    fitted, validation = train.load_and_split()
    assert validation["run_time_utc"].nunique() == 4
    assert len(validation) == 4 * 24
    assert fitted["valid_time_utc"].max() < validation["valid_time_utc"].min()
    assert fitted["run_time_utc"].nunique() == 16  # Older runs keep their shorter leads.


def test_improvement_is_reported_per_lead_block():
    lead = list(range(1, 25))
    test = pd.DataFrame({"lead_time_hour": lead, "actual_ghi": 100.0, "raw_ghi_forecast": 120.0})
    result = improvement_by_lead(test, (test["actual_ghi"] + 10).to_numpy())
    assert list(result) == ["+1 to +6", "+7 to +12", "+13 to +18", "+19 to +24"]
    assert all(block["improvement_pct"] == pytest.approx(50) for block in result.values())


def test_holdout_year_never_overlaps_training():
    run = pd.date_range("2025-01-01", "2026-03-01", freq="6h", tz="UTC")
    df = pd.DataFrame({"run_time_utc": run, "valid_time_utc": run + pd.Timedelta(hours=6)})
    train, validation, refit, test = split(df)
    assert train["valid_time_utc"].max() < validation["run_time_utc"].min()
    assert refit["valid_time_utc"].max() < test["run_time_utc"].min()
    assert len(train) and len(validation) and len(test)
