"""Export the @staging model of the LK-08 pipeline as one small file for the browser demo.

Run after src/model/lk08_register.py, with the same MLflow environment variables:
    python tools/export_demo_model.py
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "demo"
METRICS = ROOT / "reports/lk08/evaluation.json"
MODEL_NAME = os.getenv("MLOPS_REGISTERED_MODEL_NAME", "MalangSolarResidualCorrectorLK08")


def pack_forest(model) -> bytes:
    """Lay the trees out as flat arrays that demo/forecast.js reads without parsing.

    Tree count, nodes per tree, then for all nodes: threshold or leaf value (float32), right
    child (uint16) and feature index (int8, -1 for a leaf). The left child is the next node.
    """
    trees = [estimator.tree_ for estimator in model.estimators_]
    numbers, rights, features = [], [], []
    for tree in trees:
        leaf = tree.children_left < 0
        if (tree.children_left[~leaf] != np.flatnonzero(~leaf) + 1).any() or len(leaf) > 65535:
            raise ValueError("Unexpected tree layout")
        # Inputs are float32, so rounding a threshold down never changes a comparison.
        threshold = tree.threshold.astype(np.float32)
        too_high = threshold > tree.threshold
        threshold[too_high] = np.nextafter(threshold[too_high], np.float32(-np.inf))
        numbers.append(np.where(leaf, tree.value[:, 0, 0].astype(np.float32), threshold))
        rights.append(np.where(leaf, 0, tree.children_right).astype("<u2"))
        features.append(np.where(leaf, -1, tree.feature).astype(np.int8))
    header = np.array([len(trees), *(tree.node_count for tree in trees)], dtype="<u4")
    parts = (
        header,
        np.concatenate(numbers).astype("<f4"),
        *map(np.concatenate, (rights, features)),
    )
    return b"".join(part.tobytes() for part in parts)


def main() -> None:
    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///lk08-mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "staging")
    gate = json.loads(METRICS.read_text(encoding="utf-8"))
    if version.run_id != gate["candidate_run_id"] or not gate["passed"]:
        raise SystemExit("The @staging model is not the one that passed the latest quality gate.")

    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@staging")
    target = OUTPUT / "model.bin.gz"
    target.write_bytes(gzip.compress(pack_forest(model), mtime=0))
    info = {
        "config": gate["candidate_run"],
        "dvc_forecast_md5": gate["dvc_forecast_md5"],
        "validation_rows": gate["validation_rows"],
        "raw_mae": gate["raw_mae_w_m2"],
        "corrected_mae": gate["candidate_mae_w_m2"],
        "improvement_pct": gate["relative_improvement_pct"],
        "features": list(model.feature_names_in_),
    }
    (OUTPUT / "model_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"DEMO MODEL EXPORT: PASS {info['config']} {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
