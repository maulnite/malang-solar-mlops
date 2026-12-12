"""LK-06: Build labeled regression data from LK-05 DVC forecast history + ERA5.

Run from repository root:
    python src/data/build_training_dataset.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from preprocess import preprocess_era5, preprocess_forecast

HISTORY_PATH = Path("data/raw/ecmwf_ifs_history.csv")
RAW_ERA5_DIR = Path("data/raw/era5")
OUTPUT_PATH = Path("data/processed/training/ecmwf_ifs_labeled.parquet")
KEY_COLUMNS = ["source_model", "run_time_utc", "valid_time_utc"]


def era5_file(era5_dir: Path, day) -> Path:
    return era5_dir / f"era5_{day:%Y%m%d}.csv"


def split_by_label_availability(dates, era5_dir: Path = RAW_ERA5_DIR):
    """Split forecast dates into those with an ERA5 reference file and those still waiting.

    ERA5 is published several days late, so the newest forecast runs normally have no
    label yet. Those dates are skipped for now and picked up on a later run.
    """
    labeled, pending = [], []
    for day in sorted(dates):
        (labeled if era5_file(era5_dir, day).is_file() else pending).append(day)
    return labeled, pending


def main() -> None:
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(
            f"{HISTORY_PATH} not found. LK-05 DVC history must be restored locally."
        )

    # Reuse the exact LK-04 validation + time/wind feature engineering.
    features_path = preprocess_forecast(HISTORY_PATH)
    forecast = pd.read_parquet(features_path)
    forecast["valid_time_utc"] = pd.to_datetime(forecast["valid_time_utc"], utc=True)

    if forecast.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate forecast key in LK-05 history.")

    labeled_dates, pending_dates = split_by_label_availability(
        forecast["valid_time_utc"].dt.date.unique()
    )
    if not labeled_dates:
        raise FileNotFoundError(
            f"No ERA5 reference is available for any forecast date in {HISTORY_PATH}.\n"
            "Run: python src/data/ingest_data.py --source era5 --date YYYY-MM-DD"
        )
    if pending_dates:
        print("ERA5 not published yet; skipping these forecast dates until it is:")
        for day in pending_dates:
            print(f"  {day:%Y-%m-%d}  (python src/data/ingest_data.py --source era5 --date {day})")
        forecast = forecast[forecast["valid_time_utc"].dt.date.isin(labeled_dates)]

    era5_frames = []
    for forecast_date in labeled_dates:
        raw_file = era5_file(RAW_ERA5_DIR, forecast_date)
        clean_path = preprocess_era5(raw_file)
        era5_frames.append(pd.read_parquet(clean_path)[["valid_time_utc", "actual_ghi"]])

    era5 = pd.concat(era5_frames, ignore_index=True)
    era5["valid_time_utc"] = pd.to_datetime(era5["valid_time_utc"], utc=True)
    if era5.duplicated(["valid_time_utc"]).any():
        raise ValueError("Duplicate valid_time_utc in ERA5 reference files.")

    labeled = forecast.merge(
        era5,
        on="valid_time_utc",
        how="left",
        validate="many_to_one",
    )
    if labeled["actual_ghi"].isna().any():
        examples = labeled.loc[labeled["actual_ghi"].isna(), "valid_time_utc"].head(3).tolist()
        raise ValueError(f"ERA5 label missing for forecast timestamps: {examples}")

    labeled["residual"] = labeled["actual_ghi"] - labeled["raw_ghi_forecast"]
    labeled = labeled.sort_values(["run_time_utc", "valid_time_utc"]).reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(OUTPUT_PATH, index=False)

    print("\n=== LK-06 LABEL DATASET ===")
    print(f"DVC history        : {HISTORY_PATH}")
    print(f"Forecast rows      : {len(forecast)}")
    print(f"Dates pending ERA5 : {len(pending_dates)}")
    print(f"ERA5 matched rows  : {labeled['actual_ghi'].notna().sum()}")
    print(f"Unique runs        : {labeled['run_time_utc'].nunique()}")
    print(f"Daylight rows      : {(labeled['is_day'] == 1).sum()}")
    print(f"Missing target     : {labeled['residual'].isna().sum()}")
    print(f"Output             : {OUTPUT_PATH}")
    print("SUCCESS")


if __name__ == "__main__":
    main()
