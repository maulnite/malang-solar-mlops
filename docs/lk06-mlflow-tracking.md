# LK-06 MLflow experiment tracking

> Part of [Malang Solar MLOps](../README.md).

## MLflow Experiment Tracking and Model Registry (LK-06)

### Goal and Relation to the DVC Dataset

LK-06 integrates **MLflow Tracking** and **MLflow Model Registry** into the Malang solar irradiance residual-correction project. The input is the DVC-tracked ECMWF forecast history established in LK-05, enriched with time-aligned ERA5 reference GHI.

The experiment remains a **proof of concept**: the versioned ECMWF history currently includes 12 forecast rows from two model runs, yielding 10 daylight observations (6 train and 4 validation). These are enough to demonstrate reproducible logging, comparison, and model registration, but **not enough to claim generalization or production readiness**.

### Build the Supervised Dataset

From the repository root, retrieve the delayed ERA5 references needed for the two currently versioned forecast dates:

```bash
python src/data/ingest_data.py --source era5 --date 2026-09-28
python src/data/ingest_data.py --source era5 --date 2026-10-09
python src/data/build_training_dataset.py
```

`build_training_dataset.py` reuses LK-04 preprocessing, merges ECMWF with ERA5 by `valid_time_utc`, and creates:

```text
data/processed/training/ecmwf_ifs_labeled.parquet
```

For each matched timestamp, the regression target is:

```text
residual = actual_ghi - raw_ghi_forecast
corrected_ghi = max(0, raw_ghi_forecast + predicted_residual)
```

The 12 current forecast records all matched ERA5, with no missing residual targets. The supervised train/validation split is **temporal by forecast run**, not a random row split, to reduce temporal leakage. Model validation is restricted to daylight observations.

### Train and Track Experiments

The required package is `mlflow` (record the exact installed version in `requirements.txt`). In the `uv` environment, install project dependencies with:

```bash
uv pip install -r requirements.txt
```

Run the experiments:

```bash
python src/model/train.py
```

The script uses the local SQLite-backed tracking database `sqlite:///mlflow.db` and the experiment name:

```text
LK06-Malang-Solar-Residual-Correction
```

It executes three Random Forest residual regressors on the same temporal validation split:

| Run name | `n_estimators` | `max_depth` | `min_samples_leaf` |
|---|---:|---:|---:|
| RF-50-depth3 | 50 | 3 | 1 |
| RF-100-depth6 | 100 | 6 | 1 |
| RF-200-leaf2 | 200 | None | 2 |

Each successful MLflow run logs hyperparameters, validation metrics (`val_mae`, `val_rmse`, `val_bias`), raw forecast baseline MAE, the percentage MAE improvement, the fitted scikit-learn model, and experiment provenance including the LK-05 DVC forecast content hash. The experiment also records the Git revision when available.

### Observed Results — 19 October 2026

Results below were observed for **6 daylight training rows** and **4 daylight validation rows**, with a raw forecast validation MAE of **73.500 W/m²**.

| Run | Validation MAE (W/m²) | RMSE (W/m²) | Bias (W/m²) | MAE improvement |
|---|---:|---:|---:|---:|
| RF-100-depth6 | **69.750** | 86.699 | -1.510 | **+5.102%** |
| RF-50-depth3 | 70.437 | 87.510 | +0.643 | +4.168% |
| RF-200-leaf2 | 72.866 | **86.278** | -9.451 | +0.863% |

The selection criterion is **lowest validation MAE**, so `RF-100-depth6` was selected. Although `RF-200-leaf2` produced the lowest RMSE, its MAE was higher. These comparisons illustrate experiment selection behavior only; the dataset is far too small for trustworthy model-performance claims.

### MLflow UI and Model Registry

Start the local UI from the repository root:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://127.0.0.1:5000` to inspect Training runs, select the three **FINISHED** runs, and compare hyperparameters and validation metrics using the run comparison visualizations. An earlier failed run due to restricted `skops` model types may remain in the run history; exclude it from the three-run comparison.

After the three successful runs, the script registers the best model in MLflow Model Registry:

```text
Registered model : MalangSolarResidualCorrector
Version          : 1
Alias            : lk06-candidate
Selected run     : RF-100-depth6
Criterion        : minimum validation MAE
```

The alias denotes a **candidate for future evaluation**, not a deployed or production champion. Model registry entries and artifacts are retained locally in the MLflow backing store/artifact storage unless a shared tracking server is configured.

The script writes these additional outputs:

```text
reports/lk06_best_model.json
reports/lk06_experiment_summary.csv
```

`lk06_best_model.json` contains the source MLflow run ID, registered model/version/alias, model URI, validation metrics, dataset DVC MD5, and Git revision. Hyperparameters appear in the summary CSV and MLflow run. Do not handcraft run IDs: use metadata produced by the actual local execution.

### Limitations and Reproducibility

- Only two ECMWF forecast runs have been ingested into the DVC history; only one run is used for training and one for validation.
- The current MLflow registry is local. No centralized MLflow server or shared artifact backend is configured.
- The DVC remote is not configured; a fresh Codespace will not automatically receive the history dataset, even if Git has its `.dvc` metadata.
- The labeled dataset is generated locally and is excluded from ordinary Git tracking.
- MLflow Tracking and selection are demonstrated in LK-06. LK-07 subsequently demonstrates a **manual local** staging/production alias transition and programmatic model loading; automated retraining and real service deployment are not implemented.
