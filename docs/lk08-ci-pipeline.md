# LK-08 Code-triggered CI pipeline

> Part of [Malang Solar MLOps](../README.md).

## Code-Triggered End-to-End MLOps Pipeline (LK-08)

### Goal and Scope

LK-08 connects the existing LK-04–LK-07 components into a **code-triggered** training and evaluation workflow. GitHub Actions tests pull requests targeting `main` and runs the end-to-end training pipeline after a push to `main` (including a PR merge). A manual `workflow_dispatch` trigger is also available on `main`.

This is a **coursework demonstration of Code as a Trigger**, not a production deployment or an implementation of continuous ingestion and drift-triggered retraining.

### Pipeline and Reproducible Input

```text
Pull request to main -> pytest
Push/merge to main -> pytest -> bootstrap DVC V4 historical fixture
                   -> ECMWF/ERA5 preprocessing and target join
                   -> four MLflow Random Forest training runs
                   -> evaluation gate -> conditional MLflow @staging registration
                   -> GitHub Actions evidence artifacts
```

- Workflow: `.github/workflows/mlops-automation.yml`.
- Forecast fixture: `data/fixtures/lk08_ecmwf_history_v4.csv` (89,712 records, 3,738 forecast runs, 15.7 MB).
- ERA5 fixture: `data/fixtures/lk08_era5_reference.csv` (one label per valid hour, 0.7 MB).
- The forecast fixture must match the DVC V4 pointer: MD5 `4d4c00f37cc7d1aabdbff155182d0c5e`.
- `src/data/lk08_prepare.py` verifies the snapshot, reconstructs the generated files under `data/raw/`, and reuses LK-04 preprocessing and the LK-06 supervised dataset builder. Result: 89,712 labeled records (44,928 daylight).
- After a new `dvc add`, refresh both fixtures with `python tools/export_lk08_fixtures.py`.

The fixture is a **static historical snapshot committed to Git** for clean-runner reproducibility, which is acceptable at this size because no DVC remote is configured. It is not a live data pull and is not a replacement for a DVC remote. The original `data/raw/ecmwf_ifs_history.csv` remains tracked through DVC metadata, not ordinary Git.

### Training, Quality Gate, and Model Registry

- `src/model/train.py --no-register --output-dir reports/lk08` runs the three original LK-06 Random Forest configurations plus `RF-200-leaf8`, but **defers model registration**.
- `src/model/lk08_evaluate.py --min-improvement 5 --max-abs-bias 20` checks a provisional demonstration gate: relative MAE improvement >= 5%, corrected RMSE lower than raw RMSE, and absolute corrected bias <= 20 W/m².
- Only a passing evaluation can proceed to `src/model/lk08_register.py`, which registers the candidate and sets the `@staging` alias. The LK-07 `@production` model is not changed.
- The original **LK-01 project success target remains >= 10% MAE improvement**. The gate threshold stays at 5%; the V4 model reaches 15.0% on validation, above that target.

Local verification with dataset V4 on 24 December 2026, in an empty copy of the repository:

| Check | Result |
|---|---|
| Tests | 30 passed |
| Labeled data | 89,712 records; 35,898 daylight training / 9,004 daylight validation |
| Raw forecast validation MAE | 66.592 W/m² |
| Selected RF-200-leaf8 validation MAE | 56.621 W/m² |
| Selected validation RMSE / bias | 82.819 W/m² / -9.167 W/m² |
| Relative MAE improvement | 14.973% |
| LK-08 gate, registration and `@staging` loading | PASS (local) |

On the +1 to +6 hour validation forecasts, the V4 model scores 56.00 W/m² and the V3 recipe 55.49 W/m²: practically the same accuracy with four times the range.

Earlier verification with dataset V3 on 24 December 2026:

| Check | Result |
|---|---|
| Tests | 26 passed |
| Labeled data | 22,428 records; 9,039 daylight training / 2,191 daylight validation |
| Raw forecast validation MAE | 66.302 W/m² |
| Selected RF-200-leaf2 validation MAE | 55.855 W/m² |
| Selected validation RMSE / bias | 81.862 W/m² / -3.204 W/m² |
| Relative MAE improvement | 15.756% |
| LK-08 gate, registration and `@staging` loading | PASS (local) |

Original verification with dataset V2 on 8 November 2026:

| Check | Result |
|---|---|
| Unit tests | 7 passed |
| Labeled data | 12 records; 6 daylight training / 4 daylight validation |
| Raw forecast validation MAE | 73.500 W/m² |
| Selected RF-100-depth6 validation MAE | 69.750 W/m² |
| Selected validation RMSE / bias | 86.699 W/m² / -1.510 W/m² |
| Relative MAE improvement | 5.102% |
| Provisional LK-08 gate | PASS (local) |
| Model registration and `@staging` loading | PASS (local) |
| GitHub Actions end-to-end run | **PASS — workflow run #3 on `main`, 7 tests passed, training → gate → `@staging`** |

The V2 dataset was too small for a generalization claim. The V2 figures are evidence for workflow integration, **not production model performance**.

### Reproduce Locally (PowerShell)

Use an activated Python 3.11 environment from the repository root. The project uses `uv` to install into `.venv` locally; the hosted GitHub runner uses `pip`.

```powershell
uv pip install -r requirements.txt -r requirements-lk08.txt
python -m pytest -q tests/

$env:MLFLOW_TRACKING_URI = "sqlite:///lk08-mlflow.db"
$env:MLFLOW_EXPERIMENT_NAME = "LK08-Malang-Solar-CI"
$env:MLOPS_REGISTERED_MODEL_NAME = "MalangSolarResidualCorrectorLK08"

python src/data/lk08_prepare.py
python src/model/train.py --no-register --output-dir reports/lk08
python src/model/lk08_evaluate.py --min-improvement 5 --max-abs-bias 20
# Run only if the evaluation gate passed:
python src/model/lk08_register.py
```

The generated local files `lk08-mlflow.db*`, `reports/lk08/`, and MLflow artifact directories are ignored by Git. The hosted runner uses a fresh temporary SQLite tracking backend and uploads available evidence with `actions/upload-artifact`; **it is not a persistent, shared MLflow Registry**. Long-term work requires shared tracking/artifact storage, a DVC remote, fuller historical data, and label/drift-aware continuous training.

Step-by-step Windows commands: [lk08-powershell-guide.md](lk08-powershell-guide.md).
