"""LK-10: coursework-only model lifecycle promotion in Docker MLflow.

Use the LK-09 volume-backed MLflow tracking server, NOT local mlflow.db.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from pathlib import Path

import mlflow
import mlflow.pyfunc
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

NAME = "MalangSolarResidualCorrectorLK08"
POINTER = Path("data/raw/ecmwf_ifs_history.csv.dvc")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-coursework", action="store_true", help="Agree to assign local @production alias"
    )
    args = parser.parse_args()
    if not args.confirm_coursework:
        parser.error("This changes a model alias. Supply --confirm-coursework to proceed.")
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri or not uri.startswith("http://127.0.0.1:5000"):
        raise SystemExit(
            "Set MLFLOW_TRACKING_URI=http://127.0.0.1:5000 (LK-09 Docker). Refusing other stores."
        )
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    staged = client.get_model_version_by_alias(NAME, "staging")
    version = str(staged.version)
    if staged.tags.get("validation_status") != "passed":
        raise SystemExit("Staging model lacks validation_status=passed. Promotion blocked.")
    expected_hash = re.search(r"\bmd5:\s*([0-9a-f]{32})\b", POINTER.read_text(encoding="utf-8"))
    if not expected_hash or expected_hash.group(1) != staged.tags.get("source_dvc_md5"):
        raise SystemExit("DVC pointer hash mismatch. Promotion blocked.")

    try:
        existing = client.get_model_version_by_alias(NAME, "production")
    except MlflowException as exc:
        # MLflow 3.x may use INVALID_PARAMETER_VALUE for an alias that has
        # never been created. Treat ONLY this exact missing-alias case as
        # expected; preserve all other errors rather than masking them.
        missing_alias = exc.error_code == "RESOURCE_DOES_NOT_EXIST" or (
            exc.error_code == "INVALID_PARAMETER_VALUE"
            and "Registered model alias production not found" in str(exc)
        )
        if not missing_alias:
            raise
        print("No @production alias yet; creating it after validation.", flush=True)
    else:
        if str(existing.version) != version:
            raise SystemExit(
                f"@production is already v{existing.version}; refusing overwrite without review"
            )
        print(f"@production already points to v{version}; verifying model load.", flush=True)

    mlflow.pyfunc.load_model(f"models:/{NAME}/{version}")

    # MLflow stages are deprecated; aliases remain the authoritative MLflow 3 contract.
    legacy_status = "not supported"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            client.transition_model_version_stage(
                NAME, version, "Production", archive_existing_versions=False
            )
        legacy_status = "Production"
    except (MlflowException, AttributeError, NotImplementedError) as exc:
        print(f"Legacy stage transition unavailable: {type(exc).__name__} (alias still supported).")
    client.set_model_version_tag(NAME, version, "lifecycle_status", "Production")
    client.set_model_version_tag(
        NAME, version, "lifecycle_scope", "LK10_coursework_simulation_only"
    )
    client.set_registered_model_alias(NAME, "production", version)
    resolved = client.get_model_version_by_alias(NAME, "production")
    mlflow.pyfunc.load_model(f"models:/{NAME}@production")
    if str(resolved.version) != version:
        raise RuntimeError("@production alias did not resolve correctly")
    print(
        json.dumps(
            {
                "status": "PASS",
                "scope": "ACADEMIC LOCAL SIMULATION - NOT OPERATIONAL APPROVAL",
                "model": NAME,
                "version": version,
                "alias": "production",
                "legacy_stage": legacy_status,
                "source_dvc_md5": resolved.tags.get("source_dvc_md5"),
                "model_uri": f"models:/{NAME}@production",
            },
            indent=2,
        )
    )
    print("LK10 COURSEWORK MODEL PROMOTION: PASS")


if __name__ == "__main__":
    main()
