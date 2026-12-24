"""Backfill the ECMWF IFS Single Runs history and its delayed ERA5 reference.

Run from repository root:
    python src/data/backfill_history.py --start 2024-03-14 --end 2026-12-16

Every downloaded run is cached immediately, so an interrupted backfill resumes where
it stopped. The history is append-only: rows that already exist are never rewritten.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from ingest_data import (
    ERA5_URL,
    HOURLY_VARIABLES,
    IFS_MODEL,
    LATITUDE,
    LONGITUDE,
    MAX_LEAD_HOURS,
    RAW_ERA5_DIR,
    SINGLE_RUNS_URL,
    format_run,
    request_json,
)

HISTORY_PATH = Path("data/raw/ecmwf_ifs_history.csv")
CACHE_PATH = Path("data/raw/forecast/backfill/runs.jsonl")
KEY_COLUMNS = ["source_model", "run_time_utc", "valid_time_utc"]
ISO_UTC = "%Y-%m-%dT%H:%M:%SZ"
INTEGER_COLUMNS = ["relative_humidity_2m", "cloud_cover", "wind_direction_10m", "is_day"]


def run_times(start: date, end: date) -> list[str]:
    """All 00/06/12/18 UTC cycles from start to end, both days included."""
    first = datetime(start.year, start.month, start.day)
    cycles = ((end - start).days + 1) * 4
    return [format_run(first + timedelta(hours=6 * i)) for i in range(cycles)]


def read_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # A line cut off by an interrupted write is downloaded again.
        records[record["run"]] = record
    return records


def is_complete(record: dict) -> bool:
    """A run cached with a shorter forecast range must be downloaded again."""
    return bool(record.get("missing")) or len(record["hourly"]["time"]) > MAX_LEAD_HOURS


def fetch_run(run: str, attempts: int = 8) -> dict | None:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "models": IFS_MODEL,
        "run": run,
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_hours": MAX_LEAD_HOURS + 1,
        "timezone": "GMT",
    }
    for attempt in range(attempts):
        try:
            response = requests.get(SINGLE_RUNS_URL, params=params, timeout=40)
            if response.status_code == 200:
                payload = response.json()
                return {
                    "run": run,
                    "latitude": payload["latitude"],
                    "longitude": payload["longitude"],
                    "elevation": payload["elevation"],
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "hourly": payload["hourly"],
                }
            if response.status_code == 400 and "not available" in response.text:
                return {"run": run, "missing": True}
        except requests.RequestException:
            pass
        time.sleep(min(2**attempt, 30))
    return None


def download_runs(runs: list[str], cache: Path, workers: int) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    cached = {run for run, record in read_cache(cache).items() if is_complete(record)}
    pending = [run for run in runs if run not in cached]
    print(f"Runs requested: {len(runs)}; already cached: {len(runs) - len(pending)}", flush=True)
    lock, failed = threading.Lock(), []
    with cache.open("a", encoding="utf-8") as file, ThreadPoolExecutor(workers) as pool:

        def job(run: str) -> None:
            record = fetch_run(run)
            with lock:
                if record is None:
                    failed.append(run)
                    return
                file.write(json.dumps(record) + "\n")
                file.flush()

        list(pool.map(job, pending))
    if failed:
        raise SystemExit(f"{len(failed)} runs failed; run the same command again to retry them.")


def run_to_frame(record: dict) -> pd.DataFrame:
    """Convert one cached run to the snapshot schema of ingest_data.py, leads +1 to +24."""
    hourly = record["hourly"]
    run = pd.Timestamp(record["run"], tz="UTC")
    valid = pd.to_datetime(pd.Series(hourly["time"]), utc=True)
    df = pd.DataFrame(
        {
            "source_model": IFS_MODEL,
            "run_time_utc": run.strftime(ISO_UTC),
            "valid_time_utc": valid.dt.strftime(ISO_UTC),
            "valid_time_wib": valid.dt.tz_convert("Asia/Jakarta").dt.strftime(
                "%Y-%m-%dT%H:%M:%S%z"
            ),
            "lead_time_hour": ((valid - run).dt.total_seconds() / 3600).astype(int),
            **{name: hourly[name] for name in HOURLY_VARIABLES},
            "latitude": record["latitude"],
            "longitude": record["longitude"],
            "elevation_m": record["elevation"],
            "ingested_at_utc": record["fetched_at_utc"],
        }
    ).rename(columns={"shortwave_radiation": "raw_ghi_forecast"})
    # The archive has a few null values; the validator rejects them, so drop those hours here.
    df = df[df["lead_time_hour"].between(1, MAX_LEAD_HOURS)].dropna()
    return df.astype({name: int for name in INTEGER_COLUMNS})


def merge_history(history: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Append only unseen forecast hours; existing rows keep their recorded values."""
    if set(history.columns) != set(incoming.columns):
        raise ValueError("History and backfill schemas differ.")
    known = pd.MultiIndex.from_frame(history[KEY_COLUMNS])
    unseen = ~pd.MultiIndex.from_frame(incoming[KEY_COLUMNS]).isin(known)
    merged = pd.concat([history, incoming.loc[unseen, history.columns]], ignore_index=True)
    if merged.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate forecast keys after backfill.")
    return merged.sort_values(["run_time_utc", "valid_time_utc"]).reset_index(drop=True)


def fetch_era5_days(days: list[date]) -> None:
    """Request ERA5 month by month and store the same daily files as ingest_data.py."""
    RAW_ERA5_DIR.mkdir(parents=True, exist_ok=True)
    pending = [d for d in days if not (RAW_ERA5_DIR / f"era5_{d:%Y%m%d}.csv").is_file()]
    print(f"ERA5 days needed: {len(days)}; to download: {len(pending)}", flush=True)
    for month in sorted({(d.year, d.month) for d in pending}):
        wanted = [d for d in pending if (d.year, d.month) == month]
        params = {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": min(wanted).isoformat(),
            "end_date": max(wanted).isoformat(),
            "hourly": "shortwave_radiation",
            "models": "era5",
            "timezone": "GMT",
        }
        payload = request_json(ERA5_URL, params=params, retries=6)
        valid = pd.to_datetime(pd.Series(payload["hourly"]["time"]), utc=True)
        df = pd.DataFrame(
            {
                "source_model": "era5",
                "valid_time_utc": valid.dt.strftime(ISO_UTC),
                "actual_ghi": payload["hourly"]["shortwave_radiation"],
                "latitude": payload["latitude"],
                "longitude": payload["longitude"],
                "elevation_m": payload["elevation"],
                "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        for day, rows in df.groupby(valid.dt.date):
            # ERA5 arrives about five days late: an incomplete day stays pending.
            if day in wanted and rows["actual_ghi"].notna().all():
                rows.to_csv(RAW_ERA5_DIR / f"era5_{day:%Y%m%d}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--workers", type=int, default=4, help="parallel requests; more are rejected"
    )
    args = parser.parse_args()
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(f"{HISTORY_PATH} not found. Restore the LK-05 history first.")

    runs = run_times(args.start, args.end)
    download_runs(runs, CACHE_PATH, args.workers)
    cached = read_cache(CACHE_PATH)
    available = [cached[run] for run in runs if not cached[run].get("missing")]
    if not available:
        raise SystemExit("No archived run is available in this period.")
    history = pd.read_csv(HISTORY_PATH)
    merged = merge_history(history, pd.concat(map(run_to_frame, available), ignore_index=True))
    temporary = HISTORY_PATH.with_name(HISTORY_PATH.name + ".tmp")
    merged.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, HISTORY_PATH)
    fetch_era5_days(sorted(pd.to_datetime(merged["valid_time_utc"]).dt.date.unique()))

    print("=== HISTORY BACKFILL ===")
    print(f"Runs archived / not archived : {len(available)} / {len(runs) - len(available)}")
    print(f"Rows before / after          : {len(history)} / {len(merged)}")
    print(f"Unique runs                  : {merged['run_time_utc'].nunique()}")
    print("Next: dvc add data/raw/ecmwf_ifs_history.csv")


if __name__ == "__main__":
    main()
