"""LK-10 pure Python checks; do not require a live MLflow/Docker service."""
import csv
import math
from pathlib import Path

import pytest

from tools.lk10_smoke_test import build_request_from_fixture, parse_prediction, FEATURE_COLUMNS


def test_payload_uses_exact_fourteen_features():
    payload, raw = build_request_from_fixture()
    split = payload['dataframe_split']
    assert split['columns'] == FEATURE_COLUMNS
    assert len(split['columns']) == 14
    assert len(split['data']) == 1
    assert len(split['data'][0]) == 14
    assert raw == 473.0
    assert split['data'][0][6] == 473.0
    assert split['data'][0][7] == 1.0


def test_prediction_parses_valid_mlflow_response():
    assert parse_prediction({'predictions': [-48.9]}) == -48.9
    assert parse_prediction({'predictions': [[-48.9]]}) == -48.9


def test_reject_invalid_prediction_response():
    with pytest.raises(ValueError):
        parse_prediction({'predictions': []})
    with pytest.raises(ValueError):
        parse_prediction({'predictions': ['nan']})
