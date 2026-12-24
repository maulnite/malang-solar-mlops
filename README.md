# Malang Solar MLOps

[![LK08 - MLOps Code Trigger Automation](https://github.com/maulnite/malang-solar-mlops/actions/workflows/mlops-automation.yml/badge.svg)](https://github.com/maulnite/malang-solar-mlops/actions/workflows/mlops-automation.yml)

Short-term solar irradiance forecast correction for Malang, Indonesia, built as an end-to-end MLOps project: dynamic ingestion, DVC data versioning, MLflow tracking and registry, code-triggered retraining with a quality gate, containerized model serving, and Prometheus/Grafana monitoring.

**[Live demo](https://huggingface.co/spaces/maulnite/malang-solar-forecast)**: the latest ECMWF forecast for Malang, raw and corrected by the model, for the hours still ahead.

> **Scope.** This is a coursework project developed milestone by milestone (LK-02 to LK-11). The pipeline runs locally or on GitHub-hosted runners; the public demo is a static page that runs the model in the browser. It is an academic demonstration, not an operational production deployment.

## How it works

A numerical weather model (ECMWF IFS HRES, through the Open-Meteo Single Runs API) produces a raw global horizontal irradiance (GHI) forecast. A machine learning model learns that forecast's historical error against the ERA5 reanalysis and adds a correction:

```text
residual      = ERA5 reference GHI − raw forecast GHI
corrected GHI = raw forecast GHI + predicted residual
```

The scope is +1 to +24 hour lead times: a run is published several hours after it starts, so a shorter range would mostly cover hours that have already passed. ERA5 is a reference proxy, not a pyranometer in Malang, and it arrives with a delay, so labels are joined asynchronously. Details: [background](docs/background.md).

## Results

**Pipeline model**, trained by the LK-08 workflow on dataset V4 (89,712 hourly ECMWF IFS Single Runs forecasts from 3,738 runs, 2024-03-14 to 2026-12-17, labeled with ERA5). One model covers every lead time from +1 to +24 hours. It learns from 35,898 daylight forecasts up to 2026-06-13 and is validated on the 9,004 daylight forecasts after that:

| Forecast | MAE (W/m²) | RMSE (W/m²) | Bias (W/m²) | MAE improvement |
|---|---:|---:|---:|---:|
| Raw ECMWF forecast | 66.59 | 102.69 | +38.63 | baseline |
| **Corrected, RF-200-leaf8** | **56.62** | **82.82** | **−9.17** | **+15.0%** |

The same validation period also selected the best of four configurations, so this is a validation score, not an untouched test score. Consecutive runs forecast the same hours, so training rows whose hour falls inside the validation period are dropped.

**Holdout year.** `src/model/holdout_backtest.py` checks the same recipe on 2026: the configuration is selected on July–December 2025, refitted on everything before 2026, and scored on 16,816 daylight forecasts of 2026. MAE falls from 77.32 to 62.84 W/m², **18.7%** (95% interval 15.2–22.0%, resampling whole days), and the correction holds up as the lead time grows:

| Lead time | Raw MAE | Corrected MAE | Improvement |
|---|---:|---:|---:|
| +1 to +6 h | 76.91 | 61.90 | 19.5% |
| +7 to +12 h | 75.84 | 62.11 | 18.1% |
| +13 to +18 h | 77.85 | 63.17 | 18.9% |
| +19 to +24 h | 78.68 | 64.15 | 18.5% |

That model is a separate evaluation run and is not the registered one. Earlier versions of the recipe were also checked on 2026, so it is not a fully untouched test year. The two percentages cover different periods and should not be compared directly. Report: [holdout_2026.json](reports/holdout_2026.json).

**Feasibility study** (before the pipeline): the first experiment used the Historical Forecast API, which does not record when a forecast was issued. A random forest cut MAE from 75.58 to 60.21 W/m² (20.3%) on 2026-01-01 to 2026-12-05. It justified the project; its model was never deployed. Details: [background](docs/background.md).

**Pipeline verification.** The serving checks below used the previous model (dataset V3, +1 to +6 hours), run locally on Docker Desktop, Windows. The containers have not been rebuilt with the V4 model yet.

| Check | Result | Last run |
|---|---|---|
| Unit and contract tests | 39 passed | 2026-12-24 |
| CI sequence on V4: bootstrap → retrain → quality gate → MLflow `@staging` | PASS in an empty copy of the repository | 2026-12-24 |
| LK-09 Compose stack, cross-container inference | PASS | 2026-12-24 |
| MLflow Models serving, 3 Docker Compose replicas | 3/3 healthy, matching predictions | 2026-12-24 |
| Load test across the 3 replicas | 539 requests, 0 errors in 90 s, p95 latency 165 ms | 2026-12-24 |
| Prometheus targets | 3/3 UP | 2026-12-24 |
| LK-04 live ECMWF and ERA5 ingestion, duplicate-run guard, preprocessing | PASS | 2026-12-12 |
| LK-07 registry promotion and `@production` inference smoke test | PASS | 2026-12-12 |
| LK-09 volume persistence after down/up | PASS | 2026-12-12 |

The load test sends about 6 requests per second directly to each replica in turn. It checks stability at a modest load, not maximum throughput or prediction accuracy.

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
| Code-triggered retraining | GitHub Actions | Done, on a frozen snapshot of dataset V4 |
| Serving | MLflow Models behind FastAPI, Docker Compose | Done, local |
| Public demo | Static page on Hugging Face Spaces, model runs in the browser | Done, exported by hand from `@staging` |
| Scoring on new data | GitHub Actions, four times a day; results on the `scorecard` branch | Forecasts are saved before the hour happens and scored when ERA5 is published, about a week later |
| Monitoring | Prometheus, Grafana | Done, operational metrics only |
| Drift detection, scheduled retraining | n/a | Planned |

Target design, training and monitoring strategy, and roadmap: [architecture](docs/architecture.md).

## Milestones

| Milestone | What it adds | Docs |
|---|---|---|
| LK-03 / LK-04 | Dynamic ECMWF and ERA5 ingestion, preprocessing, features | [data-pipeline.md](docs/data-pipeline.md) |
| LK-05 | DVC dataset versions V1 to V4 | [lk05-dvc-versioning.md](docs/lk05-dvc-versioning.md) |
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
python src/model/holdout_backtest.py                  # optional: the 2026 holdout check
```

Extend the history itself with `python src/data/backfill_history.py --start YYYY-MM-DD --end YYYY-MM-DD`; it resumes after an interruption and never rewrites existing rows.

Lint and format checks run in CI with Ruff: `ruff check . && ruff format --check .`

Serving and monitoring need Docker; follow [LK-09](docs/lk09-docker-compose.md), [LK-10](docs/lk10-model-serving.md) and [LK-11](docs/lk11-observability.md) in order. Git does not contain the DVC cache or MLflow artifacts, so a fresh checkout bootstraps them first. Environment details and branching workflow: [development.md](docs/development.md).

## Repository structure

```text
malang-solar-mlops/
├── .devcontainer/           Codespaces / Dev Container setup
├── .github/workflows/       LK-08 CI: lint, tests, retrain, gate, Staging; daily scorecard
├── data/
│   ├── fixtures/            immutable historical snapshots used by CI
│   ├── raw/                 DVC pointer and a small tracked sample
│   └── processed/           generated Parquet (Git-ignored)
├── docs/                    milestone documentation
├── monitoring/              Prometheus and Grafana provisioning
├── reports/                 committed LK-06/LK-07 evidence and the 2026 holdout report
├── src/
│   ├── data/                ingestion, preprocessing, DVC bootstrap, API probes
│   ├── model/               training, evaluation gate, registry, holdout check
│   ├── serving/             LK-09 FastAPI service and features
│   └── monitoring/          LK-11 metrics proxy
├── demo/                    public demo page (static, runs the model in the browser)
├── tests/                   backfill, demo, scorecard and LK-08 to LK-11 regression and contract tests
├── tools/                   bootstrap, smoke and load tests, demo export, scorecard; legacy/ one-time patches
├── Dockerfile.lk09          FastAPI service image
├── Dockerfile.lk11          instrumented model-serving image
├── docker-compose.yaml      MLflow, model init, API, replicas, Prometheus, Grafana
└── pyproject.toml           Ruff configuration
```

File names keep their milestone prefix (`lk08_…`, `Dockerfile.lk09`) so each file maps to the coursework deliverable that introduced it.

## License

MIT. See [LICENSE](LICENSE).
