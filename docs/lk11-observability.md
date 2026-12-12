# LK-11 Observability with Prometheus and Grafana

> Part of [Malang Solar MLOps](../README.md).

## LK-11 — Operational Observability with Prometheus and Grafana

LK-11 extends the three-replica MLflow Models Serving service from LK-10 with **actual operational instrumentation**, **Prometheus time-series metrics**, and an **automatically provisioned Grafana dashboard**. This remains a local academic demonstration, not a production rollout or an evaluated drift detection system.

### Architecture

```text
                  Client / load-test script
                             |
                  direct requests, round-robin
                             |
               +-------------+-------------+
               |             |             |
          replica 1      replica 2      replica 3
          :8080          :8080          :8080
             |              |              |
          metrics + /invocations proxy (FastAPI)
             |              |              |
          MLflow model server on internal :8081
             |              |              |
             +--- Prometheus scrapes /metrics ---+
                             |
                     Prometheus :9090
                             |
                         Grafana :3000
```

The original Compose project remains `malang-solar-lk09` so the existing MLflow Registry and its named volume are preserved. The LK-11 serving image (`malang-solar-lk11-serving:local`) is built on top of `malang-solar-lk10-serving:local`. Each model replica provides `POST /invocations` and `/ping` through a FastAPI proxy on port 8080, and exposes a new Prometheus-compatible `GET /metrics` endpoint. The internal MLflow scoring server uses port 8081. The proxy forwards scoring payloads and responses to the backend and records request timing.

`prometheus` and `grafana` run on the same `solar-network` bridge. Prometheus uses Docker DNS service discovery for `model-serving` A records, so it scrapes **all three replicas individually**, rather than relying on one aggregated address or a fixed set of container IPs. Scraping runs every **5 seconds** with a 15-second discovery refresh. Grafana reads the Prometheus datasource and loads the dashboard from repository provisioning files.

### Monitoring metrics

| Metric | Purpose |
|---|---|
| `lk11_inference_requests_total` | Successful/failed model inference request counter (per replica) |
| `lk11_inference_request_duration_seconds` | Request-duration histogram used for p95 latency |
| `lk11_process_tree_cpu_seconds` | Cumulative CPU time for the proxy and its backend process tree |
| `lk11_process_tree_resident_memory_bytes` | Resident memory of the proxy and backend process tree |
| `lk11_last_predicted_residual_w_m2` | Latest predicted residual, a signal rather than a measured model error |
| `lk11_last_input_raw_ghi_w_m2` | Latest raw GHI forecast input |

The Grafana dashboard **Malang Solar | LK-11 Operational Monitoring** includes healthy-replica count, requests per second (total and per replica), p95 inference latency, per-replica CPU and RAM, and latest residual/raw GHI signals. A stable output signal from repeated identical requests does **not** demonstrate absence of model decay or statistical drift. Proper quality monitoring requires representative data, a baseline, and delayed ERA5 reference labels.

### How to run (Windows PowerShell)

Use this after LK-09/LK-10 model bootstrap has been completed and both the MLflow registry volume and the `malang-solar-lk10-serving:local` image are available. On a fresh checkout, run the LK-09/LK-10 prerequisites first; Git does not contain the full DVC cache or MLflow model artifacts.

```powershell
cd 'D:\Github\malang-solar-mlops'
& '.\.venv\Scripts\Activate.ps1'

# Provide a password at runtime; never commit secrets.
$secure = Read-Host 'Local Grafana admin password' -AsSecureString
$cred = New-Object System.Management.Automation.PSCredential -ArgumentList 'admin', $secure
$env:LK11_GRAFANA_ADMIN_PASSWORD = $cred.GetNetworkCredential().Password
Remove-Variable secure, cred

# tools/legacy/apply_lk11.py is only for the initial, one-time LK-11 Compose patch.
python -m pytest -q tests/
docker compose config --quiet
docker compose build model-serving
docker compose up -d --no-build --scale model-serving=3
docker compose ps -a
```

Open the monitoring surfaces:

- Prometheus targets: `http://127.0.0.1:9090/targets` (expected `lk11-model-serving` **3/3 UP**).
- Grafana: `http://127.0.0.1:3000` (log in as `admin` with your locally configured password; dashboard in the **Malang Solar** folder).
- Per-replica inference/metrics: use `docker compose port --index=1 model-serving 8080` and replace index with 2 or 3. The host-facing ports are dynamically assigned.

Sample direct /metrics verification:

```powershell
1..3 | ForEach-Object {
    $address = (docker compose port --index=$_ model-serving 8080).Trim()
    $response = Invoke-WebRequest "http://$address/metrics" -UseBasicParsing
    Write-Host "Replica $_ : HTTP $($response.StatusCode) via $address"
}
```

Generate traffic while Grafana is open:

```powershell
python tools/lk11_load_test.py --duration 90 --rps 6 --replicas 3
```

The load-test tool directly distributes requests across three host-mapped replica ports. It does **not** test an external load balancer. `--rps 6` is the configured request-generation target, not guaranteed observed throughput. The recorded local result was:

| Replica | Successful | Errors |
|---|---:|---:|
| `model-serving-1` | 155 | 0 |
| `model-serving-2` | 155 | 0 |
| `model-serving-3` | 155 | 0 |
| **Total, 90 seconds** | **465** | **0** |

Average observed throughput over the full test was approximately **5.17 requests/second** (465/90). Prometheus showed 3/3 model targets UP, while local `python -m pytest -q tests/` completed with **16 passed**. These are specific local demonstration results, not production performance benchmarks.

### Scaling, troubleshooting, and shutdown

```powershell
# Check active replica count and health
 docker compose ps -a

# Test a different number of replicas (overrides Compose default for this run)
 docker compose up -d --no-build --scale model-serving=3

# View service logs
 docker compose logs model-serving --tail 100
 docker compose logs prometheus --tail 100
 docker compose logs grafana --tail 100

# Preserve named volumes / MLflow Registry
 docker compose down
```

**Do not run `docker compose down -v` or `docker volume prune`**: these commands may delete persisted MLflow/Prometheus/Grafana state. Grafana credentials and environment secrets must never be committed to Git.

### LK-11 implementation files

- `docker-compose.yaml` — adds Prometheus/Grafana and extends the replicated model service.
- `Dockerfile.lk11` — packages the instrumented model service on the LK-10 serving image.
- `src/monitoring/lk11_metrics_proxy.py` — scoring proxy and Prometheus instrumentation.
- `monitoring/prometheus.yml` — scrape jobs, DNS discovery, and intervals.
- `monitoring/grafana/provisioning/` — Grafana datasource/dashboard provisioning.
- `monitoring/grafana/dashboards/` — operational monitoring dashboard JSON.
- `tools/legacy/apply_lk11.py` — one-time Compose patch script.
- `tools/lk11_load_test.py` — three-replica direct-request load test.
- `tests/test_lk11.py` — monitoring-related regression tests.
