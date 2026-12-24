"""Restore the DVC V3 forecast history & ERA5 reference fixture inside a clean CI runner.

Does not call external APIs, does not require DagsHub/DVC remote, and refuses
history content whose MD5 disagrees with the Git-tracked .dvc pointer.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "data/fixtures/lk08_ecmwf_history_v3.csv"
DVC_META = ROOT / "data/raw/ecmwf_ifs_history.csv.dvc"
HISTORY = ROOT / "data/raw/ecmwf_ifs_history.csv"
ERA5_FIXTURE = ROOT / "data/fixtures/lk08_era5_reference.csv"
ERA5_RAW_DIR = ROOT / "data/raw/era5"
LABELED = ROOT / "data/processed/training/ecmwf_ifs_labeled.parquet"


def compare_dvc_fixture(fixture: Path, pointer: Path) -> str:
    found = re.search(r"\bmd5:\s*([0-9a-fA-F]{32})\b", pointer.read_text(encoding="utf-8"))
    if not found:
        raise ValueError("DVC pointer has no MD5 field")
    expected = found.group(1).lower()
    actual = hashlib.md5(fixture.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Fixture integrity failure: DVC MD5={expected} but fixture MD5={actual}")
    return actual


def restore_era5(reference: pd.DataFrame, days: list[str], raw_dir: Path) -> None:
    """Split the single ERA5 fixture into the daily files that ingest_data.py produces."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    reference = reference.assign(
        valid_time_utc=pd.to_datetime(reference["valid_time_utc"], utc=True)
    )
    daily = dict(list(reference.groupby(reference["valid_time_utc"].dt.strftime("%Y%m%d"))))
    for day in days:
        if day not in daily:
            raise FileNotFoundError(f"ERA5 fixture has no reference for {day}")
        destination = raw_dir / f"era5_{day}.csv"
        expected = daily[day]
        if not destination.is_file():
            expected.assign(
                valid_time_utc=expected["valid_time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            ).to_csv(destination, index=False)
            continue
        # Avoid altering original source data on a developer's laptop.
        existing = pd.read_csv(destination)
        existing["valid_time_utc"] = pd.to_datetime(existing["valid_time_utc"], utc=True)
        known = existing.set_index("valid_time_utc")["actual_ghi"]
        found = known.reindex(expected["valid_time_utc"]).to_numpy()
        if not (found == expected["actual_ghi"].to_numpy()).all():
            raise RuntimeError(f"ERA5 local/fixture conflict on {day}; do not overwrite")


def main() -> None:
    md5 = compare_dvc_fixture(FIXTURE, DVC_META)
    forecast = pd.read_csv(FIXTURE)
    keys = ["source_model", "run_time_utc", "valid_time_utc"]
    if forecast.empty or not set(keys).issubset(forecast) or forecast.duplicated(keys).any():
        raise ValueError("Invalid or duplicated forecast fixture records")
    times = pd.to_datetime(forecast["valid_time_utc"], utc=True, errors="raise")
    days = sorted(times.dt.strftime("%Y%m%d").unique())
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    if HISTORY.exists():
        if hashlib.md5(HISTORY.read_bytes()).hexdigest() != md5:
            raise RuntimeError("Local DVC history differs; stop rather than overwrite it")
    else:
        shutil.copyfile(FIXTURE, HISTORY)

    restore_era5(pd.read_csv(ERA5_FIXTURE), days, ERA5_RAW_DIR)
    print(f"DVC V3 MD5: {md5}; history={len(forecast)} rows, ERA5 days={len(days)}", flush=True)
    subprocess.run([sys.executable, "src/data/build_training_dataset.py"], cwd=ROOT, check=True)
    labeled = pd.read_parquet(LABELED)
    if labeled.empty or len(labeled) != len(forecast) or labeled["residual"].isna().any():
        raise ValueError("Training dataset integrity failure")
    print(f"LK08 DATA BOOTSTRAP: PASS ({len(labeled)} labeled rows)", flush=True)


if __name__ == "__main__":
    main()
