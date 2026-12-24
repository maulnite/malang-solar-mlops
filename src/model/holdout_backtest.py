"""One-time holdout check of the training recipe on a full year it never saw.

Run after src/data/lk08_prepare.py (or build_training_dataset.py):
    python src/model/holdout_backtest.py

The train.py configurations are compared on July-December 2025 only. The winner is
refitted on everything before 2026 and scored once on 2026. This estimates how well the
recipe generalizes; it does not register or replace the model trained by the pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from train import CONFIGS, DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE

VALIDATION_START = pd.Timestamp("2025-07-01", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
REPORT = Path("reports/holdout_2026.json")


def metrics(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float]:
    error = forecast - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float(error.mean()),
    }


def correct(config: dict, train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    params = {k: v for k, v in config.items() if k != "name"}
    model = RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(train[FEATURE_COLUMNS].astype(float), train["residual"])
    residual = model.predict(target[FEATURE_COLUMNS].astype(float))
    return np.clip(target["raw_ghi_forecast"].to_numpy() + residual, 0, None)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Return train, validation, refit (all before 2026) and test rows without time overlap."""
    run, valid = df["run_time_utc"], df["valid_time_utc"]
    return (
        df[valid < VALIDATION_START],
        df[(run >= VALIDATION_START) & (valid < TEST_START)],
        df[valid < TEST_START],
        df[run >= TEST_START],
    )


def daily_bootstrap_interval(test: pd.DataFrame, corrected: np.ndarray) -> list[float]:
    """95% interval of the MAE improvement, resampling whole days."""
    actual = test["actual_ghi"].to_numpy()
    day = test["valid_time_utc"].dt.tz_convert("Asia/Jakarta").dt.date.to_numpy()
    raw_error = np.abs(test["raw_ghi_forecast"].to_numpy() - actual)
    errors = pd.DataFrame({"raw": raw_error, "model": np.abs(corrected - actual)})
    totals = errors.groupby(day).sum().to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    draws = totals[rng.integers(0, len(totals), (2000, len(totals)))].sum(axis=1)
    return np.percentile(100 * (1 - draws[:, 1] / draws[:, 0]), [2.5, 97.5]).tolist()


def improvement_by_lead(test: pd.DataFrame, corrected: np.ndarray) -> dict[str, dict]:
    """MAE before and after correction for each six-hour block of forecast lead time."""
    actual, raw = test["actual_ghi"].to_numpy(), test["raw_ghi_forecast"].to_numpy()
    lead, result = test["lead_time_hour"].to_numpy(), {}
    for first in range(1, int(lead.max()) + 1, 6):
        rows = (lead >= first) & (lead < first + 6)
        before = metrics(actual[rows], raw[rows])["mae"]
        after = metrics(actual[rows], corrected[rows])["mae"]
        result[f"+{first} to +{first + 5}"] = {
            "rows": int(rows.sum()),
            "raw_mae": before,
            "corrected_mae": after,
            "improvement_pct": 100 * (1 - after / before),
        }
    return result


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    train, validation, refit, test = split(df[df["is_day"] == 1].copy())
    if min(map(len, (train, validation, test))) < 1000:
        raise SystemExit("Not enough history for a holdout year; run the backfill first.")

    actual = validation["actual_ghi"].to_numpy()
    scores = {c["name"]: metrics(actual, correct(c, train, validation))["mae"] for c in CONFIGS}
    winner = min(CONFIGS, key=lambda config: scores[config["name"]])

    actual = test["actual_ghi"].to_numpy()
    corrected = correct(winner, refit, test)
    raw_metrics = metrics(actual, test["raw_ghi_forecast"].to_numpy())
    model_metrics = metrics(actual, corrected)
    result = {
        "selected_config": winner["name"],
        "validation_mae_2025h2": scores,
        "refit_rows": len(refit),
        "test_rows": len(test),
        "test_period_utc": [str(test["valid_time_utc"].min()), str(test["valid_time_utc"].max())],
        "raw_forecast": raw_metrics,
        "corrected": model_metrics,
        "mae_improvement_pct": 100 * (1 - model_metrics["mae"] / raw_metrics["mae"]),
        "mae_improvement_ci95_pct": daily_bootstrap_interval(test, corrected),
        "by_lead_time_hour": improvement_by_lead(test, corrected),
    }
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
