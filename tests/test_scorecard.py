"""The scorecard may only count forecasts that were saved before the hour happened."""

import pandas as pd
import pytest
from node_helper import needs_node, node

pytestmark = needs_node
TOOL = "tools/scorecard.mjs"
RUN = pd.Timestamp("2026-12-24T06:00", tz="UTC")


def ms(hours):
    return (RUN + pd.Timedelta(hours=hours)).timestamp() * 1000


def stamp(hours):
    return (RUN + pd.Timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


def saved(hour, raw, corrected):
    row = {"run_time_utc": stamp(0), "valid_time_utc": stamp(hour), "saved_at_utc": stamp(7)}
    return {**row, "raw_ghi": str(raw), "corrected_ghi": str(corrected)}


def report(forecasts, era5, now=200):
    body = "console.log(JSON.stringify(demo.buildReport(input.saved, input.era5, input.now)))"
    return node(body, TOOL, saved=forecasts, era5=era5, now=ms(now))


def test_only_new_daylight_hours_still_ahead_are_saved():
    hours = {17: 1, 18: 1, 19: 1, 20: 0}
    rows = [
        {"time": ms(h), "lead_time_hour": h, "is_day": d, "raw_ghi_forecast": 9, "corrected": 8.123}
        for h, d in hours.items()
    ]
    body = """console.log(JSON.stringify(
      demo.unsaved(input.saved, input.run, input.rows, "m", input.now)))"""
    added = node(body, TOOL, saved=[saved(19, 9, 8)], run=ms(0), rows=rows, now=ms(17))
    assert [row["valid_time_utc"] for row in added] == [stamp(18)]
    assert added[0]["corrected_ghi"] == "8.12"


def test_incomplete_era5_days_keep_waiting():
    hourly = {
        "time": ["2026-12-18T22:00", "2026-12-18T23:00", "2026-12-19T00:00", "2026-12-19T01:00"],
        "shortwave_radiation": [0, 20, 200, None],
    }
    days = node("console.log(JSON.stringify(demo.completeDays(input.h)))", TOOL, h=hourly)
    assert [row["valid_time_utc"] for row in days] == [
        "2026-12-18T22:00:00Z",
        "2026-12-18T23:00:00Z",
    ]


def test_report_scores_only_hours_with_a_reference():
    forecasts = [saved(18, 300, 220), saved(19, 100, 190), saved(20, 999, 0)]
    era5 = [{"valid_time_utc": stamp(h), "actual_ghi": "200"} for h in (18, 19)]
    result = report(forecasts, era5)
    assert (result["saved_forecasts"], result["waiting_for_era5"]) == (3, 1)
    assert result["overall"]["raw_mae"] == 100
    assert result["overall"]["corrected_mae"] == 15
    assert result["overall"]["improvement_pct"] == pytest.approx(85)
    assert result["overall"]["corrected_bias"] == 5


def test_page_text_is_honest_in_every_state():
    def describe(value):
        body = "console.log(JSON.stringify(demo.describeReport(input.report)))"
        return node(body, "demo/scorecard.js", report=value)

    era5 = [{"valid_time_utc": stamp(18), "actual_ghi": "200"}]
    assert describe(report([], [])) is None
    assert "first results are expected around 31 Dec 2026" in describe(
        report([saved(18, 1, 1)], [])
    )
    worse = describe(report([saved(18, 210, 220)], era5))
    assert "100% higher" in worse and "still a short period" in worse
