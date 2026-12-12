# Architecture, strategy and roadmap

> Part of [Malang Solar MLOps](../README.md).

## Target MLOps Architecture

The target production workflow is:

```mermaid
flowchart LR
    A[ECMWF IFS Forecast] --> B[Dynamic Data Ingestion]
    B --> C[Data Validation]
    C --> D[Raw Forecast Storage]
    D --> E[Preprocessing]
    E --> F[Feature Engineering]
    F --> G[Champion ML Model]
    G --> H[Corrected GHI Forecast]
    H --> I[Prediction Store]

    J[ERA5 Reanalysis] --> K[Delayed Reference Ingestion]
    K --> L[Reference Join]
    I --> L

    L --> M[Performance & Drift Monitoring]
    M --> N{Retraining Trigger}

    N -->|Triggered| O[Train Challenger]
    O --> P[MLflow]
    P --> Q{Better than Champion?}

    Q -->|Yes| G
    Q -->|No| R[Keep Current Champion]
```

The final system is planned to incorporate:

| Component | Technology |
|---|---|
| Source control | GitHub |
| Development environment | GitHub Codespaces |
| Workflow automation | GitHub Actions |
| Data versioning | DVC |
| Experiment tracking | MLflow |
| Model registry | MLflow Model Registry |
| Model serving | MLflow Models / containerized service |
| Containerization | Docker |
| Service orchestration | Docker Compose |
| Metrics collection | Prometheus |
| Monitoring dashboard | Grafana |

---

## Continuous Training Strategy

The project will use a **hybrid continuous-training strategy** instead of retraining the model after every new observation.

Candidate retraining can be triggered by:

1. **Scheduled evaluation** — periodic challenger training.
2. **Performance degradation** — increasing rolling MAE, RMSE, or bias.
3. **Data drift** — persistent changes in meteorological feature distributions or prediction behavior.

Retraining does not automatically replace the production model.

A newly trained **challenger** must first be evaluated against the current **champion** using recent temporally held-out data.

Only a challenger that satisfies the model acceptance criteria should eventually be promoted in a deployed system. **LK-07 currently simulates registry promotion locally**; it does not implement an automated production gate or real deployment.

---

## Monitoring Strategy

The future production system is designed to monitor three main areas.

### Model Performance

- Rolling MAE
- Rolling RMSE
- Rolling bias
- Raw forecast vs corrected forecast performance

### Data Health

- Missing values
- Schema validity
- Value ranges
- Data freshness
- Feature drift
- Prediction drift

### Service Health

- Prediction requests
- Prediction errors
- Inference latency
- Data ingestion status

LK-11 now implements local operational Prometheus metrics and a provisioned Grafana dashboard. Statistical drift monitoring and delayed-label model-quality evaluation remain future work.

---

## Current Data Pipeline

The LK-04 ingestion/preprocessing pipeline, LK-05 DVC history, and LK-06/LK-07 local learning/model lifecycle demonstrations connect as follows:

```text
                 Dynamic Data Sources
                         │
          ┌──────────────┴──────────────┐
          │                             │
          ▼                             ▼
   ECMWF IFS HRES                     ERA5
          │                             │
          ▼                             ▼
   ingest_data.py                ingest_data.py
 --source forecast               --source era5
          │                             │
          ▼                             ▼
 data/raw/forecast/              data/raw/era5/
          │                             │
          ▼                             ▼
   preprocess.py                  preprocess.py
 --source forecast               --source era5
          │                             │
          ▼                             ▼
data/processed/features/    data/processed/era5/
          │                             │
          └──────────────┬──────────────┘
                         │
                         ▼
              LK-06 PoC valid_time join
                         │
                         ▼
                  residual target
                         │
                         ▼
              training-ready dataset
```

The LK-04 pipeline completes dynamic ingestion and automated preprocessing while preserving the delayed nature of the ERA5 reference. LK-05 also feeds ECMWF raw snapshots into `update_history.py`, creating `data/raw/ecmwf_ifs_history.csv` for DVC versioning. LK-06 now uses the DVC history snapshot, joins it with delayed ERA5, and runs a **small local MLflow proof of concept** for model tracking and registration. This join is not yet a complete production-scale, continuously updated training pipeline. LK-07 adds the Version 2 challenger, simulated Staging/Production promotion of V1 through MLflow, and a local `@production` inference smoke test.

---

## Project Direction

The repository has progressed from **problem formulation and datasource feasibility** to ingestion/preprocessing (LK-04), local dataset versioning (LK-05), MLflow experiment tracking and candidate registration (LK-06), and a manually controlled registry/inference simulation (LK-07). LK-08 adds GitHub Actions code-triggered testing, training, validation, and Staging registration. LK-09 adds a **local Docker Compose demonstration** with a persistent MLflow Tracking/Registry service, one-shot model bootstrap, and a FastAPI inference service. LK-10 adds MLflow Models serving through `/invocations`, a model image built from a coursework-only `@production` alias, and three healthy Docker Compose replicas responding consistently. These remain academic demonstrations, **not an operational production deployment or a measured throughput improvement**.

LK-11 now instruments three MLflow Models replicas with Prometheus and Grafana. Local verification captured 3/3 targets UP, 465 successful direct requests with zero errors during 90 seconds, and 16 passing regression tests. Observed residual/raw-GHI signals are not proof of statistically validated data drift.

The following stages have now been implemented:

```text
datasource feasibility
        ↓
Single Runs validation
        ↓
dynamic forecast ingestion
        ↓
ERA5 reference ingestion
        ↓
idempotent ingestion
        ↓
automated preprocessing
        ↓
basic feature engineering
        ↓
aggregated forecast history
        ↓
DVC versioning (V1 → V2)
        ↓
ERA5 join and residual label (PoC)
        ↓
3 Random Forest MLflow runs
        ↓
Model Registry candidate v1
        ↓
Version 2 challenger in same Registry
        ↓
V1/V2 comparison (validation MAE)
        ↓
V1 Staging → local Production alias
        ↓
model loading + inference smoke test PASS
        ↓
LK08 hosted GitHub Actions workflow PASS (run #3)
        ↓
7 pytest tests PASS on GitHub runner
        ↓
RF retraining → quality gate → @staging PASS
        ↓
LK09 Docker Compose: MLflow + model-init + FastAPI
        ↓
Service discovery, prediction, and volume persistence PASS
        ↓
10 local regression tests PASS
```

The next major milestones are:

1. collect substantially more ECMWF Single Runs history with matching delayed ERA5 labels,
2. build and DVC-version the final production training dataset,
3. configure a shared DVC remote for reproducible `dvc push`/`dvc pull`,
4. move local MLflow tracking and artifacts to an accessible shared backend,
5. train and validate future challengers on a representative temporal holdout,
6. harden the local LK-09 Docker Compose service and deploy only a properly evaluated, approved champion model,
7. extend GitHub Actions from static-fixture, code-triggered training to scheduled data ingestion, delayed-label refresh, and drift-triggered retraining,
8. monitor system and model performance,
9. detect drift and performance degradation,
10. automate retraining and benchmark challengers against the champion,
11. deploy improved models through a controlled workflow.

The long-term objective is a reproducible pipeline capable of:

```text
fetch
  ↓
validate
  ↓
preprocess
  ↓
feature engineering
  ↓
predict
  ↓
store
  ↓
observe
  ↓
monitor
  ↓
retrain
  ↓
evaluate
  ↓
deploy
```

while keeping the production model, datasets, experiments, and infrastructure versioned and reproducible.
