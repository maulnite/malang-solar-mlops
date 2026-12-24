"""Tests run without API access, DVC cache, model artifacts, or MLflow server."""

from pathlib import Path

import pandas as pd
import pytest

from src.model.lk08_evaluate import compute_gate


def test_lk04_sample_forecast_integrity():
    path = Path("data/raw/sample/ecmwf_ifs_sample.csv")
    df = pd.read_csv(path)
    assert len(df) == 6
    required = {
        "source_model",
        "run_time_utc",
        "valid_time_utc",
        "lead_time_hour",
        "raw_ghi_forecast",
        "temperature_2m",
        "cloud_cover",
        "is_day",
    }
    assert required.issubset(df.columns)
    assert not df.duplicated(["source_model", "run_time_utc", "valid_time_utc"]).any()
    assert df["lead_time_hour"].tolist() == [1, 2, 3, 4, 5, 6]
    assert (df["raw_ghi_forecast"] >= 0).all()


def test_gate_passes_small_lk06_demo():
    result = compute_gate(69.75, 86.699, -1.51, 73.5, 95.0)
    assert result["passed"] is True
    assert result["project_target_10pct_met"] is False


def test_gate_blocks_regression():
    result = compute_gate(79.0, 99.0, 25.0, 73.5, 95.0)
    assert result["passed"] is False
    assert result["checks"]["mae_improvement_ge_pilot_threshold"] is False


def test_gate_rejects_nan():
    with pytest.raises(ValueError, match="Non-finite"):
        compute_gate(float("nan"), 86, 0, 73, 100)


def test_gate_can_enforce_stricter_ten_percent_goal():
    result = compute_gate(69.75, 86.699, -1.51, 73.5, 95.0, min_improvement_pct=10.0)
    assert result["passed"] is False


def test_frozen_dvc_v3_matches_pointer():
    from src.data.lk08_prepare import compare_dvc_fixture

    digest = compare_dvc_fixture(
        Path("data/fixtures/lk08_ecmwf_history_v3.csv"),
        Path("data/raw/ecmwf_ifs_history.csv.dvc"),
    )
    assert digest == "bf47dd49dcdad40334dd208471000cd4"


def test_dvc_integrity_blocks_modified_fixture(tmp_path):
    from src.data.lk08_prepare import compare_dvc_fixture

    fixture = tmp_path / "history.csv"
    pointer = tmp_path / "history.csv.dvc"
    fixture.write_bytes(b"modified-history")
    pointer.write_text("outs:\n- md5: 5ed231ffe84c086adc1ee80957693395\n")
    with pytest.raises(ValueError, match="Fixture integrity failure"):
        compare_dvc_fixture(fixture, pointer)


def test_every_forecast_hour_has_an_era5_label():
    forecast = pd.read_csv("data/fixtures/lk08_ecmwf_history_v3.csv")
    reference = pd.read_csv("data/fixtures/lk08_era5_reference.csv")
    assert not forecast.duplicated(["source_model", "run_time_utc", "valid_time_utc"]).any()
    assert not reference["valid_time_utc"].duplicated().any()
    assert forecast["valid_time_utc"].isin(reference["valid_time_utc"]).all()


def test_restore_era5_never_overwrites_conflicting_local_data(tmp_path):
    from src.data.lk08_prepare import restore_era5

    reference = pd.DataFrame(
        {
            "source_model": "era5",
            "valid_time_utc": ["2026-09-28T01:00:00Z", "2026-09-28T02:00:00Z"],
            "actual_ghi": [424.0, 666.0],
        }
    )
    restore_era5(reference, ["20260928"], tmp_path)
    restore_era5(reference, ["20260928"], tmp_path)  # Identical data is accepted again.
    target = tmp_path / "era5_20260928.csv"
    target.write_text(target.read_text().replace("666.0", "1.0"))
    with pytest.raises(RuntimeError, match="conflict on 20260928"):
        restore_era5(reference, ["20260928"], tmp_path)
    with pytest.raises(FileNotFoundError, match="20260929"):
        restore_era5(reference, ["20260929"], tmp_path)
