"""Label join must wait for delayed ERA5 instead of failing on the newest forecast runs."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))

from build_training_dataset import split_by_label_availability  # noqa: E402


def test_dates_without_era5_are_pending(tmp_path):
    (tmp_path / "era5_20260928.csv").write_text("x", encoding="utf-8")
    (tmp_path / "era5_20261009.csv").write_text("x", encoding="utf-8")
    dates = [date(2026, 12, 12), date(2026, 9, 28), date(2026, 10, 9)]

    labeled, pending = split_by_label_availability(dates, tmp_path)

    assert labeled == [date(2026, 9, 28), date(2026, 10, 9)]
    assert pending == [date(2026, 12, 12)]


def test_all_dates_labeled_when_every_file_exists(tmp_path):
    (tmp_path / "era5_20260928.csv").write_text("x", encoding="utf-8")

    labeled, pending = split_by_label_availability([date(2026, 9, 28)], tmp_path)

    assert labeled == [date(2026, 9, 28)]
    assert pending == []
