# LK-09 Docker Compose orchestration

> Part of [Malang Solar MLOps](../README.md).

## LK-09 — Docker Compose: MLflow Tracking + Residual Correction API

This coursework stack is a **multi-container demonstration**, not a publicly secured or production-ready deployment.
It extends the LK-08 frozen DVC V2 dataset and model-quality gate. The stack is separate from the developer's local LK-07 SQLite database.

### Services and dependency graph

```text
mlflow (persistent SQLite backend + artifacts volume, healthy)
   ↓
model-init (verified DVC fixture → training → gate → @staging, exits 0)
   ↓
api (FastAPI → http://mlflow:5000 → models:/MalangSolarResidualCorrectorLK08@staging)
```

Compose's custom bridge network is `solar-network`. Other containers use **service name `mlflow`**, not `localhost`, for remote MLflow calls. The MLflow backend and artifacts are stored on the named volume `mlflow_data`. The API has no direct mount of the MLflow volume; model loading proves actual inter-container communication.

### Start (Docker Desktop + Compose V2)

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps -a
docker compose logs model-init --tail 80
python tools/lk09_smoke_test.py
```

Local UI URLs: `http://127.0.0.1:5000` (MLflow), `http://127.0.0.1:8000/docs` (FastAPI Swagger), `http://127.0.0.1:8000/model-info` (live cross-container registry lookup).

`model-init` is a **one-shot job**; its status after success is `Exited (0)`, which is expected. `mlflow` and `api` should show `Up (healthy)`. The bootstrap detects an existing `@staging` alias and reuses it after Compose restarts instead of repeatedly creating versions.

### Verify persistence without deleting the named volume

```powershell
docker compose down
docker compose up -d
docker compose ps -a
docker compose logs model-init --tail 30
python tools/lk09_smoke_test.py
```

The second run should report `LK09 BOOTSTRAP: REUSED existing ...`. **Do not use `docker compose down -v`** during the persistence demonstration because `-v` removes named volumes.

### Evidence and scope

Capture: `docker compose config --quiet` output (validation), `docker compose ps`, logs showing bootstrap and registry PASS, browser screenshots of `/model-info` + `/docs` or a successful prediction, network/service discovery (`docker compose exec api python -c "import urllib.request; print(urllib.request.urlopen('http://mlflow:5000/version').read().decode())"`), and persistence after down/up. A new `model-init` run trains on dataset V3 (9,039 daylight rows). Existing volumes keep their earlier model, because the bootstrap reuses a registered `@staging` version.

### Verified execution — 21 November 2026

This verification used the model trained on dataset V2. The stack was re-verified with the V3 model on 24 December 2026; see [Serving dataset V3](#serving-dataset-v3).

Local validation on Windows with Docker Desktop (Linux engine), Compose V2, and Python virtual environment:

| Check | Actual result |
|---|---|
| `docker compose config --quiet` | PASS (no error) |
| `docker compose up -d --build` | Image built; all 3 services started in the intended order |
| `docker compose ps -a` | `mlflow` and `api` Up (healthy); one-shot `model-init` Exited (0) |
| Bootstrap and registry | `LK09 BOOTSTRAP: PASS`, registry Version 1, alias `@staging` |
| API health and model info | `status=ok`, `model_loaded=true`, registry lookup resolves Version 1 |
| API → MLflow service discovery | `http://mlflow:5000/version` returned `3.17.1` from inside `api` |
| End-to-end prediction test | PASS; raw GHI 473.0, residual −48.9, corrected GHI 424.1 W/m² |
| Volume persistence | After `docker compose down` and `up -d`, model-init reported `REUSED ... version=1` |
| Provenance persistence | Model version unchanged = True; DVC MD5 unchanged = True |
| Regression tests | `python -m pytest -q tests/` → 10 passed |

The sample prediction above demonstrates **successful model serving**, not verified improvement against real-time measured GHI. The model is a small historical, academic Staging candidate; LK-01's 10% performance target has not been demonstrated on the LK-08 snapshot. MLflow and the API are bound to `127.0.0.1` on the host, and this stack is **not** intended for public-facing production use.

### Verification commands (PowerShell)

```powershell
docker compose ps -a
docker compose exec api python -c "import urllib.request; print(urllib.request.urlopen('http://mlflow:5000/version', timeout=10).read().decode())"
Invoke-RestMethod 'http://127.0.0.1:8000/health' | ConvertTo-Json
Invoke-RestMethod 'http://127.0.0.1:8000/model-info' | ConvertTo-Json
python tools/lk09_smoke_test.py
python -m pytest -q tests/
```

Relevant source files: `docker-compose.yaml`, `Dockerfile.lk09`, `.dockerignore`, `requirements-lk09.txt`, `src/serving/lk09_api.py`, `src/serving/lk09_features.py`, `tools/lk09_bootstrap.py`, `tools/lk09_smoke_test.py`, and `tests/test_lk09.py`.

### Serving dataset V3

The bootstrap reuses a registered `@staging` model, and `tools/lk10_promote.py` refuses to move an existing `@production` alias. To serve a model trained on a new dataset without touching the previous registry, start the stack under a new Compose project name, which gets its own volumes:

```powershell
$env:COMPOSE_PROJECT_NAME = 'malang-solar-v3'
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
docker compose build mlflow
docker compose up -d --no-build --wait api          # trains, gates and registers the model
python tools/lk09_smoke_test.py
python tools/lk10_promote.py --confirm-coursework
mlflow models build-docker --model-uri 'models:/MalangSolarResidualCorrectorLK08@production' --name 'malang-solar-lk10-serving:local' --env-manager local
docker compose build model-serving
docker compose up -d --no-build --wait --scale model-serving=3 model-serving prometheus grafana
python tools/lk11_load_test.py --duration 90 --rps 6 --replicas 3
```

`LK11_GRAFANA_ADMIN_PASSWORD` must be set first; see [LK-11](lk11-observability.md). Verified on 24 December 2026:

| Check | Result |
|---|---|
| Model trained by `model-init` | RF-200-leaf2, validation MAE 55.855 W/m² (15.756% below raw), same as GitHub Actions |
| Dataset hash reported by the API | `bf47dd49dcdad40334dd208471000cd4` (V3) |
| Sample prediction, API and all 3 replicas | raw GHI 473.0, residual −22.5, corrected GHI 450.5 W/m² |
| Load test | 539 requests, 0 errors in 90 s |
| Latency from Prometheus | median 79 ms, p95 165 ms |
| Memory per replica | about 710 MB |
