# Detailed development status

> Part of [Malang Solar MLOps](../README.md).

## Current Development Status

| Stage | Status |
|---|---|
| Problem formulation | ✅ Completed |
| Historical data feasibility | ✅ Completed |
| ERA5 reference feasibility | ✅ Completed |
| Temporal ML sanity test | ✅ Completed |
| Standardized repository structure | ✅ Completed |
| GitHub Codespaces setup | ✅ Completed |
| Codespaces dependency validation | ✅ Completed |
| GitHub Flow infrastructure branch | ✅ Completed |
| ECMWF IFS Single Runs validation | ✅ Completed |
| Dynamic ECMWF forecast ingestion | ✅ Completed |
| ERA5 delayed-reference ingestion | ✅ Completed |
| Idempotent ingestion simulation | ✅ Completed |
| Automated forecast preprocessing | ✅ Completed |
| Automated ERA5 preprocessing | ✅ Completed |
| Basic feature engineering | ✅ Completed |
| LK-06 forecast–ERA5 labeled dataset (12 rows, V2) | ✅ Completed (PoC) |
| Full Single Runs dataset, V3 (22,428 rows, March 2024 – December 2026) | ✅ Completed |
| Lead times extended to +24 h, V4 (89,712 rows) | ✅ Completed |
| DVC initialization and local dataset versioning | ✅ Completed |
| DVC V1 and V2 comparison | ✅ Completed |
| DVC remote storage | ⏳ Not configured |
| MLflow experiment tracking (LK-06) | ✅ Completed (local PoC) |
| Three Random Forest hyperparameter runs | ✅ Completed (LK-06 PoC) |
| Model Registry candidate (Version 1) | ✅ Completed (local) |
| LK-07 challenger registration (Version 2) | ✅ Completed (local) |
| LK-07 V1/V2 selection using temporal validation MAE | ✅ Completed (PoC) |
| LK-07 Staging → Production lifecycle simulation | ✅ Completed (local) |
| LK-07 `@production` model loading and inference smoke test | ✅ PASS (local) |
| LK-07 DVC–MLflow lineage manifest | ✅ Completed |
| LK-08 local code-triggered pipeline (tests, training, evaluation, staging) | ✅ PASS (local demonstration) |
| LK-08 GitHub Actions automated execution | ✅ PASS — PR #6, run #3 on `main` ([evidence](https://github.com/maulnite/malang-solar-mlops/actions/runs/42470506087)) |
| LK-09 Docker Compose orchestration | ✅ PASS — MLflow + FastAPI + one-shot model-init |
| LK-09 custom bridge network and service discovery | ✅ PASS — API reached `mlflow:5000` (3.17.1) |
| LK-09 named-volume persistence | ✅ PASS — Registry V1 and DVC MD5 preserved after Compose down/up |
| LK-09 end-to-end inference | ✅ PASS — corrected GHI 424.1 W/m² (demo fixture) |
| LK-10 academic `@production` alias | ✅ Version 1, still same Registry artifact |
| LK-10 local MLflow Models serving | ✅ `/invocations` HTTP 200; residual -48.9 W/m² |
| LK-10 Docker model image | ✅ `malang-solar-lk10-serving:local` (local) |
| LK-10 Docker Compose 3 replicas | ✅ `model-serving-1/2/3` healthy |
| LK-10 3-replica inference smoke test | ✅ 3/3 PASS; corrected GHI 424.1 W/m² |
| LK-08 + LK-09 + LK-10 regression tests | ✅ 13 passed (local) |
| LK-11 observability regression tests | ✅ 16 passed (local) |
| LK-11 three-replica load test | ✅ 465 successful / 0 errors in 90 s |
| Actual production service deployment | ⏳ Not implemented |
| Retraining on V3 through the LK-08 pipeline (validation MAE −15.8%) | ✅ PASS (local) |
| Retraining on V4 through the LK-08 pipeline (validation MAE −15.0%) | ✅ PASS (local) |
| 2026 holdout check of the +1 to +24 h recipe (MAE −18.7%) | ✅ Completed |
| Serving containers rebuilt with the V3 model, 3 replicas, 539 requests / 0 errors | ✅ PASS (local) |
| Serving containers rebuilt with the V4 model | ⏳ Planned |
| [Public demo](https://huggingface.co/spaces/maulnite/malang-solar-forecast) with the V4 model and the latest forecast | ✅ Completed |
| Automatic daily scoring of the demo's forecasts (`scorecard.yml`) | ✅ Implemented; first ERA5 results come about a week after the first saved forecast |
| Model serving | ✅ LK-10 MLflow Models local `/invocations` + 3 Docker replicas (`@production` academic simulation; not operational deployment) |
| Code-triggered CI and automated retraining (LK-08) | ✅ PASS — GitHub-hosted test → retrain → gate → Staging (historical snapshot) |
| Drift monitoring | ⏳ Planned |
| Prometheus & Grafana monitoring (LK-11) | ✅ Completed (local, 3/3 targets UP) |
| Automated continuous training | ⏳ Planned |
