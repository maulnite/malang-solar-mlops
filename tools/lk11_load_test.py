"""Send a modest round-robin request stream to three LK11 model-serving replicas.

This is client-side direct-to-replica traffic, NOT automatic load balancing.
Example: python tools/lk11_load_test.py --duration 90 --rps 6
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.lk10_smoke_test import build_request_from_fixture, parse_prediction  # noqa: E402 (needs sys.path above)


def discover(index: int) -> str:
    result = subprocess.check_output(
        ["docker", "compose", "port", f"--index={index}", "model-serving", "8080"],
        cwd=ROOT,
        text=True,
    ).strip()
    return f"http://127.0.0.1:{int(result.rsplit(':', 1)[1])}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--rps", type=float, default=6)
    parser.add_argument("--replicas", type=int, default=3)
    args = parser.parse_args()
    if not 5 <= args.duration <= 600 or not 0.1 <= args.rps <= 30 or not 1 <= args.replicas <= 10:
        parser.error("Allowed: duration 5..600 seconds, rps 0.1..30, replicas 1..10")
    payload, raw = build_request_from_fixture()
    content = json.dumps(payload).encode()
    endpoints = [discover(i) for i in range(1, args.replicas + 1)]
    print("Targets:", *endpoints, sep="\n  ", flush=True)
    counts = [0] * args.replicas
    errors = [0] * args.replicas
    start = time.monotonic()
    next_send = start
    sent = 0
    while time.monotonic() - start < args.duration:
        i = sent % args.replicas
        req = urllib.request.Request(
            endpoints[i] + "/invocations",
            data=content,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                pred = parse_prediction(json.load(response))
            if not math.isfinite(pred) or not math.isfinite(raw + pred):
                raise ValueError("Non-finite output")
            counts[i] += 1
        except Exception as exc:
            errors[i] += 1
            print(f"Request {sent + 1} replica {i + 1}: {exc}", flush=True)
        sent += 1
        next_send += 1 / args.rps
        remaining = next_send - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
    print(
        "LK11 LOAD TEST RESULTS: "
        + json.dumps(
            {
                "passed_per_replica": counts,
                "errors_per_replica": errors,
                "total_sent": sent,
                "elapsed_s": round(time.monotonic() - start, 2),
            }
        )
    )
    if any(errors) or any(c == 0 for c in counts):
        raise SystemExit("LK11 LOAD TEST: FAIL; investigate service logs")
    print("LK11 LOAD TEST: PASS (direct requests to each replica; not load-balanced)")


if __name__ == "__main__":
    main()
