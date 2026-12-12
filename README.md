# Malang Solar MLOps

[![LK08 - MLOps Code Trigger Automation](https://github.com/maulnite/malang-solar-mlops/actions/workflows/mlops-automation.yml/badge.svg)](https://github.com/maulnite/malang-solar-mlops/actions/workflows/mlops-automation.yml)

Short-term solar irradiance forecast correction for Malang, Indonesia, built as an end-to-end MLOps project: dynamic ingestion, DVC data versioning, MLflow tracking and registry, code-triggered retraining with a quality gate, containerized model serving, and Prometheus/Grafana monitoring.

> **Scope.** This is a coursework project developed milestone by milestone (LK-02 to LK-11). Every component runs locally or on GitHub-hosted runners. It is an academic demonstration, not an operational production deployment.

## How it works

A numerical weather model (ECMWF IFS HRES, through the Open-Meteo Single Runs API) produces a raw global horizontal irradiance (GHI) forecast. A machine learning model learns that forecast's historical error against the ERA5 reanalysis and adds a correction:

```text
residual      = ERA5 reference GHI − raw forecast GHI
corrected GHI = raw forecast GHI + predicted residual
```

The scope is +1 to +6 hour lead times. ERA5 is a reference proxy, not a pyranometer in Malang, and it arrives with a delay, so labels are joined asynchronously. Details: [background](docs/background.md).

## Results

**Feasibility study** (Historical Forecast API, 31,800 hourly observations, trained 2023–2025, tested on 2026 daylight hours):

| Model | MAE (W/m²) | RMSE (W/m²) | Bias (W/m²) | MAE improvement |
|---|---:|---:|---:|---:|
| Raw forecast | 79.41 | 120.13 | +49.71 | baseline |
| Linear regression correction | 65.93 | 94.97 | +19.67 | +16.98% |
| **Random forest correction** | **61.42** | **92.28** | **+4.81** | **+22.66%** |
| HistGradientBoosting correction | 61.70 | 93.00 | +9.04 | +22.31% |

These numbers come from the feasibility stage. Final benchmarks will be recomputed on ECMWF IFS Single Runs data, which keeps forecast initialization and lead time explicit.

**Pipeline verification** (local demonstration evidence, see the milestone docs):

| Check | Result |
|---|---|
| Unit and contract tests | 16 passed |
| CI: bootstrap DVC v2 → retrain → quality gate → MLflow `@staging` | PASS on GitHub Actions |
| MLflow Models serving, 3 Docker Compose replicas | 3/3 healthy, matching predictions |
| Load test across the 3 replicas | 465 requests, 0 errors in 90 s |
| Prometheus targets | 3/3 UP, p95 latency on Grafana |

## Architecture

```mermaid
flowchart LR
    A[ECMWF IFS forecast] --> B[Ingest and validate]
    B --> C[Preprocess and features]
    C --> D[(DVC dataset)]
    E[ERA5 reference, delayed] --> F[Label join]
    D --> F
    F --> G[Train, GitHub Actions]
    G --> H{Quality gate}
    H -->|pass| I[(MLflow registry)]
    I --> J[3 model replicas, FastAPI proxy]
    J --> K[Prometheus]
    K --> L[Grafana]
```

| Component | Technology | Status |
|---|---|---|
| Data versioning | DVC (local cache) | Done; no shared remote yet |
| Experiment tracking, registry | MLflow | Done, local backend |
| Code-triggered retraining | GitHub Actions | Done, on a historical fixture |
| Serving | MLflow Models behind FastAPI, Docker Compose | Done, local |
| Monitoring | Prometheus, Grafana | Done, operational metrics only |
| Drift detection, scheduled retraining | n/a | Planned |

Target design, training and monitoring strategy, and roadmap: [architecture](docs/architecture.md).

## Milestones

| Milestone | What it adds | Docs |
|---|---|---|
| LK-03 / LK-04 | Dynamic ECMWF and ERA5 ingestion, preprocessing, features | [data-pipeline.md](docs/data-pipeline.md) |
| LK-05 | DVC dataset versions V1 and V2 | [lk05-dvc-versioning.md](docs/lk05-dvc-versioning.md) |
| LK-06 | MLflow experiment tracking, first registered model | [lk06-mlflow-tracking.md](docs/lk06-mlflow-tracking.md) |
| LK-07 | Registry versions, Staging/Production aliases, inference smoke test | [lk07-model-registry.md](docs/lk07-model-registry.md) |
| LK-08 | GitHub Actions: test → retrain → gate → Staging | [lk08-ci-pipeline.md](docs/lk08-ci-pipeline.md) |
| LK-09 | Docker Compose: MLflow server, model init, FastAPI | [lk09-docker-compose.md](docs/lk09-docker-compose.md) |
| LK-10 | MLflow Models serving, 3 replicas | [lk10-model-serving.md](docs/lk10-model-serving.md) |
| LK-11 | Prometheus metrics, Grafana dashboard, load test | [lk11-observability.md](docs/lk11-observability.md) |

Full status checklist: [development-status.md](docs/development-status.md).

## Quick start

Python 3.11. Open in GitHub Codespaces (the dev container installs everything), or locally:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -r requirements-lk08.txt
python -m pytest -q tests/
```

Run the CI pipeline locally on the committed historical fixture:

```bash
export MLFLOW_TRACKING_URI=sqlite:///lk08-mlflow.db   # PowerShell: $env:MLFLOW_TRACKING_URI="sqlite:///lk08-mlflow.db"
python src/data/lk08_prepare.py
python src/model/train.py --no-register --output-dir reports/lk08
python src/model/lk08_evaluate.py --min-improvement 5 --max-abs-bias 20
python src/model/lk08_register.py
```

Lint and format checks run in CI with Ruff: `ruff check . && ruff format --check .`

Serving and monitoring need Docker; follow [LK-09](docs/lk09-docker-compose.md), [LK-10](docs/lk10-model-serving.md) and [LK-11](docs/lk11-observability.md) in order. Git does not contain the DVC cache or MLflow artifacts, so a fresh checkout bootstraps them first. Environment details and branching workflow: [development.md](docs/development.md).

## Repository structure

```text
malang-solar-mlops/
├── .devcontainer/           Codespaces / Dev Container setup
├── .github/workflows/       LK-08 CI: lint, tests, retrain, gate, Staging
├── data/
│   ├── fixtures/            immutable historical snapshots used by CI
│   ├── raw/                 DVC pointer and a small tracked sample
│   └── processed/           generated Parquet (Git-ignored)
├── docs/                    milestone documentation
├── monitoring/              Prometheus and Grafana provisioning
├── reports/                 committed LK-06/LK-07 evidence
├── src/
│   ├── data/                ingestion, preprocessing, DVC bootstrap, API probes
│   ├── model/               training, evaluation gate, registry
│   ├── serving/             LK-09 FastAPI service and features
│   └── monitoring/          LK-11 metrics proxy
├── tests/                   LK-08 to LK-11 regression and contract tests
├── tools/                   bootstrap, smoke and load tests; legacy/ one-time patches
├── Dockerfile.lk09          FastAPI service image
├── Dockerfile.lk11          instrumented model-serving image
├── docker-compose.yaml      MLflow, model init, API, replicas, Prometheus, Grafana
└── pyproject.toml           Ruff configuration
```

File names keep their milestone prefix (`lk08_…`, `Dockerfile.lk09`) so each file maps to the coursework deliverable that introduced it.

## License

MIT. See [LICENSE](LICENSE).
