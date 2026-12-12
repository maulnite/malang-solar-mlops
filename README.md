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

**Feasibility study**, re-run on 2026-12-12 with `src/data/probe_openmeteo_solar.py` and `src/model/sanity_baseline.py` (Historical Forecast API, 34,440 hourly rows; trained on 13,172 daylight hours of 2023–2025, tested on 4,075 daylight hours from 2026-01-01 to 2026-12-05):

| Model | MAE (W/m²) | RMSE (W/m²) | Bias (W/m²) | MAE improvement |
|---|---:|---:|---:|---:|
| Raw forecast | 75.58 | 114.07 | +44.87 | baseline |
| Linear regression correction | 64.97 | 91.93 | +14.32 | +14.04% |
| **Random forest correction** | **60.21** | **89.29** | **+2.92** | **+20.34%** |
| HistGradientBoosting correction | 60.16 | 88.85 | +4.67 | +20.40% |

An earlier snapshot with a shorter 2026 test period gave +22.66% for the random forest; the gain stays around 20% as the test year grows. These numbers come from the feasibility stage. Final benchmarks will be recomputed on ECMWF IFS Single Runs data, which keeps forecast initialization and lead time explicit.

**Pipeline verification**, full local run of LK-04 to LK-11 on 2026-12-12 (Docker Desktop, Windows):

| Check | Result |
|---|---|
| Unit and contract tests | 18 passed |
| LK-04 live ECMWF and ERA5 ingestion, duplicate-run guard, preprocessing | PASS |
| CI: bootstrap DVC v2 → retrain → quality gate → MLflow `@staging` | PASS locally and on GitHub Actions |
| LK-07 registry promotion and `@production` inference smoke test | PASS |
| LK-09 Compose stack, cross-container inference, volume persistence | PASS, corrected GHI 424.1 W/m² |
| MLflow Models serving, 3 Docker Compose replicas | 3/3 healthy, matching predictions |
| Load test across the 3 replicas | 540 requests, 0 errors in 90 s |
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
