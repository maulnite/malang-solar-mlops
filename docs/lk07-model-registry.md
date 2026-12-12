# LK-07 Model registry and inference readiness

> Part of [Malang Solar MLOps](../README.md).

## MLflow Model Registry, Model Versioning, and Inference Readiness (LK-07)

### Goal and Scope

LK-07 extends the LK-06 model artifact into a controlled local model lifecycle. It registers a second version, compares both versions, demonstrates the legacy `None → Staging → Production` progression requested in the coursework, tracks DVC lineage in a lightweight YAML manifest, and loads the version selected for the **local Production simulation** for an inference smoke test.

**Scope warning:** `Production` below is a registry label/alias on a local MLflow instance. There is no deployed inference service, real-time monitoring, or production-validated model. With six training and four validation samples, this remains an educational proof of concept.

### Model Registry Versions and Selection

Both versions use the same feature columns, DVC forecast dataset version, and forecast-run-based temporal split. The target is the ERA5–ECMWF residual, and the selection criterion is **minimum daylight validation MAE**.

| Property | Version 1 (LK-06) | Version 2 (LK-07) |
|---|---:|---:|
| Model | Random Forest | Random Forest |
| `n_estimators` | 100 | 150 |
| `max_depth` | 6 | 5 |
| `min_samples_leaf` | 1 | 1 |
| `random_state` | 42 | 42 |
| Validation MAE (W/m²) ↓ | **69.750** | 70.820 |
| Validation RMSE (W/m²) ↓ | **86.699** | 86.988 |
| Validation bias (W/m²) | −1.510 | −3.873 |
| Legacy model stage (final) | **Production** | None |
| Registry role | Selected for local Production simulation | Challenger |

Version 1 is selected because its MAE is **1.070 W/m² lower** than Version 2 on the same four-row validation set. The result is a decision for the coursework simulation, **not** evidence of reliable out-of-sample superiority.

Registry details:

```text
Registered model : MalangSolarResidualCorrector
Version 1 run ID : dd660965540c45a286eb238e70411f00
Version 2 run ID : 6aa9e20405df4dd7b21eabf3f09c193b
Selected version : 1
Active model URI : models:/MalangSolarResidualCorrector@production
Challenger alias : lk07-challenger → Version 2
Dataset DVC MD5 : 5ed231ffe84c086adc1ee80957693395
```

The `@production` alias resolves to **Version 1** and is the source of truth for the local inference smoke test. The `@staging` alias also points to Version 1 from the preceding transition. `@lk06-candidate` (V1) and `@lk07-challenger` (V2) are also visible in MLflow UI. Aliases and legacy stages are distinct concepts.

### Prerequisites and Local Tracking

Execute commands **from the repository root**, using the same machine and Python environment that still hold the LK-06 SQLite database, its MLflow artifact store, the LK-05 DVC data, and the locally generated labeled training dataset:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import mlflow; print(mlflow.__version__)"
dvc status
Test-Path mlflow.db
Test-Path reports/lk06_best_model.json
Test-Path data/processed/training/ecmwf_ifs_labeled.parquet
```

The LK-07 script refuses to proceed without the LK-06 registry Version 1 and checks that the DVC forecast hash still matches the earlier model provenance. **Do not rerun `dvc init` or retrain LK-06 just to perform LK-07.**

Local MLflow UI:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://127.0.0.1:5000` and navigate to **Model Registry → MalangSolarResidualCorrector**. Note that the SQLite URI is a local path, not a shared public tracking server.

### Register Version 2

Inspect the registry before registration:

```powershell
python src/model/lk07_registry.py status
```

Train the challenger and create Version 2:

```powershell
python src/model/lk07_registry.py register-v2
```

This command trains a Random Forest with 150 trees, max depth 5, and min leaf size 1; logs its metrics and artifact in MLflow experiment `LK07-Malang-Solar-Model-Lifecycle`; registers Version 2 in `MalangSolarResidualCorrector`; and sets the alias `lk07-challenger`. It also writes `reports/lk07_model_registry.yaml`.

**Do not rerun `register-v2` once Version 2 exists.** The script prevents silently generating another model version.

Check both versions:

```powershell
python src/model/lk07_registry.py status
```

### Local Staging and Production Transition

To reproduce the recorded lifecycle simulation with the selected Version 1:

```powershell
python src/model/lk07_registry.py stage --version 1
python src/model/lk07_registry.py production --version 1
python src/model/lk07_registry.py status
```

The initial Version 1 stage was `None`. The Staging command records the Staging transition and sets `@staging` to V1. The Production command then records the Production transition and sets `@production` (and `@champion`) to V1.

MLflow legacy model-version stages are deprecated. For compatibility with the coursework, the script tries a legacy stage transition but uses the **modern alias `production`** to resolve the model during inference. Running the Staging command again *after* Production can change the legacy stage back to Staging; finish the sequence with the Production command.

The registry version's `aliases` list in some local SDK metadata responses was displayed as `[]`, even though aliases were visible in MLflow UI and could be resolved successfully. Verify the active version using the explicit `Staging alias` / `Production alias` values printed by the script and the successful alias-based model load, rather than interpreting the list `aliases: []` in the manifest as absence of an alias.

### Programmatic Inference Smoke Test

After the Production alias points to the intended version, execute:

```powershell
python src/model/lk07_registry.py infer
```

The script loads the saved artifact with MLflow's PyFunc interface:

```python
model = mlflow.pyfunc.load_model("models:/MalangSolarResidualCorrector@production")
```

It uses one feature row from the existing local validation data and computes:

```text
corrected_ghi = max(0, raw_forecast_ghi + predicted_residual)
```

Observed local LK-07 smoke-test output:

| Field | Value |
|---|---:|
| Registry alias resolved | `@production` → V1 |
| Forecast valid time (UTC) | `2026-10-09 07:00:00+00:00` |
| Raw forecast GHI | 662.0 W/m² |
| Predicted residual | −52.2 W/m² |
| Corrected forecast GHI | **609.8 W/m²** |
| ERA5 reference (offline check only) | 474.0 W/m² |
| Result | **`INFERENCE SMOKE TEST: PASS`** |

The smoke test verifies that a registered model artifact can be **resolved, loaded, and used to compute a finite prediction** with the expected features. It does not establish general model quality or a deployed inference endpoint. ERA5 is included only as a delayed/offline reference and is **not** required to execute forecast-time inference.

The generated evidence file is:

```text
reports/lk07_inference_result.json
```

### DVC–MLflow Metadata and Data Lineage

The registry manifest is stored at:

```text
reports/lk07_model_registry.yaml
```

It records:

- the model name and local MLflow backend URI;
- the LK-05 DVC pointer `data/raw/ecmwf_ifs_history.csv.dvc` and MD5 `5ed231ffe84c086adc1ee80957693395`;
- the local labeled dataset path;
- Version 1 and Version 2, their run IDs and registered model URIs;
- validation MAE/RMSE and hyperparameters;
- the training Git revisions (`c510b50` for V1, `791e6c4` for V2);
- the active `staging_version` and `production_version` (both V1 in the recorded run);
- `local_simulation_only: true`.

This metadata connects the **versioned forecast source** to the **specific training runs** and selected model version. It does not copy model weights into Git, version the labeled training Parquet itself with DVC, or make local MLflow artifacts remotely accessible.

### Versioning, Reproducibility, and Remaining Work

Git should track:

```text
src/model/lk07_registry.py
reports/lk07_model_registry.yaml
reports/lk07_inference_result.json
README.md
```

Git intentionally ignores `mlflow.db*`, `mlruns/`, `mlartifacts/`, the local Python virtual environment, DVC cache, and generated feature/training files. Model binary artifacts are still owned by the **local MLflow artifact store**.

LK-07 establishes **manual local model lifecycle management and inference readiness at the artifact level**, but not online serving or safe automated release promotion. Future work includes significantly expanding the training data, proper temporal validation, versioning labeled datasets in DVC, shared MLflow tracking/artifact storage, API/container serving, monitoring, and controlled deployment gates.
