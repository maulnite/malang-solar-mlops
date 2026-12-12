"""Per-replica Prometheus metrics proxy for MLflow Models from LK-10.

Runs MLflow's original scoring server bound to internal 127.0.0.1:8081,
and forwards /invocations and /ping from public :8080 without altering
payload/response. Exposes Prometheus /metrics from the same replica.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
import uvicorn
from fastapi import FastAPI, Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

BACKEND_PORT = int(os.environ.get("LK11_BACKEND_PORT", "8081"))
PROXY_PORT = int(os.environ.get("LK11_PROXY_PORT", "8080"))
MODEL_DIR = os.environ.get("MLFLOW_MODEL_DIR", "/opt/ml/model")

REQUESTS = Counter("lk11_inference_requests_total", "Inference responses by outcome", ["result"])
LATENCY = Histogram(
    "lk11_inference_request_duration_seconds",
    "End-to-end proxy inference latency in seconds",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10),
)
PREDICTION = Gauge(
    "lk11_last_predicted_residual_w_m2",
    "Latest MLflow predicted residual (proxy indicator, not measured drift)",
)
RAW_GHI = Gauge(
    "lk11_last_input_raw_ghi_w_m2", "Latest raw forecast GHI from dataframe_split payload"
)
CPU = Gauge(
    "lk11_process_tree_cpu_seconds", "Cumulative CPU seconds in proxy + MLflow child processes"
)
MEMORY = Gauge(
    "lk11_process_tree_resident_memory_bytes", "Sum of RSS bytes in proxy + MLflow children"
)
BACKEND_READY = Gauge(
    "lk11_backend_ready", "Whether original MLflow scoring server responded to /ping"
)


def extract_raw_ghi(payload: dict) -> float | None:
    """Safely extract raw GHI for monitoring from standard MLflow dataframe_split."""
    if not isinstance(payload, dict):
        return None
    frame = payload.get("dataframe_split")
    if not isinstance(frame, dict):
        return None
    columns = frame.get("columns")
    rows = frame.get("data")
    if not isinstance(columns, list) or not isinstance(rows, list) or not rows:
        return None
    try:
        val = float(rows[0][columns.index("raw_ghi_forecast")])
    except (ValueError, TypeError, IndexError):
        return None
    return val if math.isfinite(val) else None


def extract_residual(payload: dict) -> float | None:
    if not isinstance(payload, dict):
        return None
    vals = payload.get("predictions")
    if not isinstance(vals, list) or not vals:
        return None
    try:
        val = vals[0]
        if isinstance(val, list):
            val = val[0]
        val = float(val)
    except (TypeError, ValueError, IndexError):
        return None
    return val if math.isfinite(val) else None


def _forward(
    method: str, path: str, body: bytes | None = None, content_type: str = "application/json"
):
    req = urllib.request.Request(
        f"http://127.0.0.1:{BACKEND_PORT}{path}",
        data=body,
        headers={"Content-Type": content_type} if body is not None else {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            return res.status, res.read(), res.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "application/json")


def _update_resource_metrics():
    parent = psutil.Process(os.getpid())
    group = [parent]
    try:
        group.extend(parent.children(recursive=True))
    except (psutil.Error, OSError):
        pass
    cpu = 0.0
    mem = 0.0
    for proc in group:
        try:
            cpu_times = proc.cpu_times()
            cpu += cpu_times.user + cpu_times.system
            mem += proc.memory_info().rss
        except (psutil.Error, OSError):
            continue
    CPU.set(cpu)
    MEMORY.set(mem)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (Path(MODEL_DIR) / "MLmodel").is_file():
        raise RuntimeError(f"Embedded MLflow model not found at {MODEL_DIR}/MLmodel")
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "models",
        "serve",
        "--model-uri",
        MODEL_DIR,
        "--host",
        "127.0.0.1",
        "--port",
        str(BACKEND_PORT),
        "--env-manager",
        "local",
    ]
    process = subprocess.Popen(command)
    app.state.backend_process = process
    print(
        f"LK11 metrics proxy listening :{PROXY_PORT}; original MLflow scoring at 127.0.0.1:{BACKEND_PORT}",
        flush=True,
    )
    try:
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


app = FastAPI(title="LK11 Instrumented MLflow Model Serving", lifespan=lifespan)


@app.get("/ping")
async def ping():
    if app.state.backend_process.poll() is not None:
        BACKEND_READY.set(0)
        return Response("MLflow backend exited", status_code=503)
    try:
        status, body, content_type = await asyncio.to_thread(_forward, "GET", "/ping")
        BACKEND_READY.set(1 if status == 200 else 0)
        return Response(body, status_code=status, media_type=content_type)
    except (urllib.error.URLError, TimeoutError, OSError):
        BACKEND_READY.set(0)
        return Response("MLflow backend not ready", status_code=503)


@app.post("/invocations")
async def invocations(request: Request):
    body = await request.body()
    start = time.perf_counter()
    try:
        status, upstream, content_type = await asyncio.to_thread(
            _forward,
            "POST",
            "/invocations",
            body,
            request.headers.get("content-type", "application/json"),
        )
    except (urllib.error.URLError, TimeoutError, OSError):
        REQUESTS.labels(result="error").inc()
        LATENCY.observe(time.perf_counter() - start)
        return Response("MLflow scoring backend unavailable", status_code=503)
    LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels(result="success" if 200 <= status < 300 else "error").inc()
    if 200 <= status < 300:
        try:
            raw = extract_raw_ghi(json.loads(body))
            res = extract_residual(json.loads(upstream))
            if raw is not None:
                RAW_GHI.set(raw)
            if res is not None:
                PREDICTION.set(res)
        except (json.JSONDecodeError, UnicodeError):
            pass
    return Response(upstream, status_code=status, media_type=content_type)


@app.get("/metrics")
def metrics():
    _update_resource_metrics()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PROXY_PORT, workers=1)
