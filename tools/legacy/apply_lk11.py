"""Idempotently patch LK-10 Compose in-place for LK-11 observability.

Requires the LK-10 main version of docker-compose.yaml; creates a backup
one directory above the repo. Does NOT modify persistent Docker volumes.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
compose = ROOT / "docker-compose.yaml"
branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
if branch != "feat/lk11-observability":
    raise SystemExit(
        f"Refusing to edit on branch {branch}; switch to feat/lk11-observability first"
    )
original = compose.read_text(encoding="utf-8-sig")
if "image: malang-solar-lk11-serving:local" in original and "\n  prometheus:\n" in original:
    print("LK11 Compose patch already applied; nothing changed.")
    raise SystemExit(0)
needle = "  model-serving:\n    image: malang-solar-lk10-serving:local\n"
if (
    original.count(needle) != 1
    or "\nnetworks:\n" not in original
    or "\nvolumes:\n  mlflow_data:" not in original
):
    raise SystemExit(
        "Unexpected Compose baseline; refusing unsafe patch. Please inspect docker-compose.yaml"
    )
backup = ROOT.parent / "malang-solar-mlops-LK10-compose-backup.yaml"
backup.write_text(original, encoding="utf-8")
updated = original.replace(
    needle,
    """  model-serving:
    image: malang-solar-lk11-serving:local
    build:
      context: .
      dockerfile: Dockerfile.lk11
""",
    1,
)
new_services = """
  # LK-11: DNS discovery automatically tracks all model-serving replica IPs.
  prometheus:
    image: prom/prometheus:v3.16.0
    command:
      - --config.file=/etc/prometheus/prometheus.yml
      - --storage.tsdb.path=/prometheus
      - --storage.tsdb.retention.time=7d
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus_data:/prometheus
    ports:
      - '127.0.0.1:${LK11_PROMETHEUS_PORT:-9090}:9090'
    depends_on:
      model-serving:
        condition: service_started
    networks:
      - solar-network
    restart: unless-stopped

  grafana:
    image: grafana/grafana:13.3.2
    environment:
      GF_SECURITY_ADMIN_USER: admin
      GF_SECURITY_ADMIN_PASSWORD: ${LK11_GRAFANA_ADMIN_PASSWORD:?Set LK11_GRAFANA_ADMIN_PASSWORD in PowerShell first}
      GF_USERS_ALLOW_SIGN_UP: 'false'
      GF_ANALYTICS_REPORTING_ENABLED: 'false'
    volumes:
      - grafana_data:/var/lib/grafana
      - ./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro
      - ./monitoring/grafana/dashboards:/etc/grafana/dashboards:ro
    ports:
      - '127.0.0.1:${LK11_GRAFANA_PORT:-3000}:3000'
    depends_on:
      - prometheus
    networks:
      - solar-network
    restart: unless-stopped
"""
updated = updated.replace("\nnetworks:\n", new_services + "\nnetworks:\n", 1)
updated = updated.replace(
    "\nvolumes:\n  mlflow_data:",
    "\nvolumes:\n  prometheus_data:\n  grafana_data:\n  mlflow_data:",
    1,
)
compose.write_text(updated, encoding="utf-8", newline="\n")
print("LK11 COMPOSE PATCH: PASS")
print("Backup:", backup)
print(
    "Updated: model-serving instrumented image; prometheus; grafana; persistent monitoring volumes"
)
