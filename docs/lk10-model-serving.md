# LK-10 MLflow Models serving and scaling

> Part of [Malang Solar MLOps](../README.md).

## LK-10 — MLflow Models Serving and Docker Compose Scaling

**Scope:** academic lifecycle simulation and horizontal scaling, not an operational production deployment. Reuses the LK-09 Docker MLflow persistent volume. The production alias is set only after reviewing the LK-08 quality-gate metadata. The historical model was evaluated on four daylight validation rows and does not meet the original LK-01 10% target.

### Start the LK-09 registry

```powershell
docker compose up -d --build mlflow model-init api
docker compose ps -a
```

The `model-init` job should exit `0` and reuse the existing Staging model. **Never run `docker compose down -v`** as that would delete the volume.

### Simulated Production selection in the LK-09 Docker Registry

```powershell
& .\.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python tools/lk10_promote.py --confirm-coursework
```

The script verifies Staging `validation_status=passed`, matches the DVC V2 MD5 hash, confirms the model artifact loads, and sets the `@production` alias for this **local academic simulation**. It does not modify the older local LK-07 SQLite registry, create a new registered version, or deploy into a real production environment. Older MLflow stage transitions are deprecated; the alias is authoritative.

### Local serving with MLflow Models

Run in a **separate terminal**, while MLflow Docker remains active:

```powershell
& .\.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
mlflow models serve --model-uri 'models:/MalangSolarResidualCorrectorLK08@production' --host 127.0.0.1 --port 5001 --env-manager local
```

From the original terminal, exercise the real `/invocations` endpoint:

```powershell
python tools/lk10_smoke_test.py --url http://127.0.0.1:5001
```

Input is **14 numeric model features**, not the 10-parameter FastAPI forecast request from LK-09. Output is a *predicted residual*; calculate corrected GHI as `max(0, raw_ghi_forecast + predicted_residual)`.

### Build dedicated MLflow Model Docker image

Stop only the local serving process with `Ctrl+C` once the API test is complete; leave the LK-09 Docker containers running for registry access. From the active venv:

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
mlflow models build-docker --model-uri 'models:/MalangSolarResidualCorrectorLK08@production' --name 'malang-solar-lk10-serving:local' --env-manager local
docker images malang-solar-lk10-serving
```

The built image embeds the selected model artifact and serves MLflow Python-function `/invocations` on container port 8080. The image is built once and then reused by each replica. Building may require substantial Docker disk space and memory.

### Three replicas using Compose

The LK-10 `model-serving` service in `docker-compose.yaml` includes `deploy.replicas: 3` and publishes container port 8080 to **dynamically selected host ports bound to 127.0.0.1**, avoiding collisions with LK-09 FastAPI port 8000.

```powershell
docker compose config --quiet
docker compose up -d --no-build --scale model-serving=3
docker compose ps -a
docker compose port --index=1 model-serving 8080
docker compose port --index=2 model-serving 8080
docker compose port --index=3 model-serving 8080
python tools/lk10_smoke_test.py --replicas 3
python -m pytest -q tests/
```

Each of the three MLflow serving replicas has its own ephemeral localhost port. `tools/lk10_smoke_test.py --replicas 3` sends the same sample through all three instances and checks for matching residual predictions. **Three running replicas demonstrate horizontal capacity scaling, not measured throughput improvement or automatic load balancing.** A separate reverse proxy/load balancer and load tests would be required to claim those properties.

### Shutdown

```powershell
docker compose down
```

Do not use `-v`. After restarting Docker Desktop, use `docker compose up -d --no-build` if the serving image is still available locally.

### Evidence for LK-10 report

1. MLflow Registry: Version 1 alias `production` (coursework only).
2. Local `mlflow models serve` startup with model URI and port 5001.
3. Request/response `/invocations`, including 14 feature columns and predicted residual.
4. `mlflow models build-docker` success and resulting image `malang-solar-lk10-serving:local`.
5. `docker compose ps -a` showing `model-serving-1`, `model-serving-2`, `model-serving-3` healthy.
6. Dynamic host port mappings and `--replicas 3` smoke test showing all three replicas respond.
7. Test suite results and final GitHub PR.

Relevant code: `docker-compose.yaml`, `tools/lk10_promote.py`, `tools/lk10_smoke_test.py`, `tests/test_lk10.py`.
