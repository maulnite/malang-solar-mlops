// Score the public demo on forecasts that were saved before the hour happened.
//
//     node tools/scorecard.mjs <folder>
//
// Each run saves the newest forecast to forecasts.csv, adds the ERA5 days that have been
// published since to era5.csv, and rewrites report.json, which the demo page displays.

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { correct, latestForecast, loadModel, toWib, upcoming } from "../demo/forecast.js";

const DEMO = "https://maulnite-malang-solar-forecast.static.hf.space";
const ERA5_URL = "https://archive-api.open-meteo.com/v1/archive";
const DAY = 24 * 3600e3;
const FORECAST_COLUMNS =
  "run_time_utc valid_time_utc lead_time_hour saved_at_utc model raw_ghi corrected_ghi".split(" ");
const ERA5_COLUMNS = ["valid_time_utc", "actual_ghi"];

const iso = (time) => new Date(time).toISOString().slice(0, 19) + "Z";
const day = (time) => new Date(time).toISOString().slice(0, 10);
const wibDay = (time) => day(toWib(time));

export function readCsv(path) {
  if (!existsSync(path)) return [];
  const [header, ...lines] = readFileSync(path, "utf8").trim().split("\n");
  const names = header.split(",");
  return lines.map((line) => {
    const cells = line.split(",");
    return Object.fromEntries(names.map((name, i) => [name, cells[i]]));
  });
}

function writeCsv(path, columns, rows) {
  const lines = rows.map((row) => columns.map((name) => row[name]).join(","));
  writeFileSync(path, [columns.join(","), ...lines].join("\n") + "\n");
}

/** Daylight hours still ahead that were not saved from this run before. */
export function unsaved(saved, run, rows, model, now) {
  const known = new Set(saved.map((row) => row.run_time_utc + row.valid_time_utc));
  return upcoming(rows, now)
    .filter((row) => row.is_day === 1 && !known.has(iso(run) + iso(row.time)))
    .map((row) => ({
      run_time_utc: iso(run),
      valid_time_utc: iso(row.time),
      lead_time_hour: row.lead_time_hour,
      saved_at_utc: iso(now),
      model,
      raw_ghi: row.raw_ghi_forecast,
      corrected_ghi: row.corrected.toFixed(2),
    }));
}

/** Only complete days: ERA5 arrives about five days late and fills in hour by hour. */
export function completeDays({ time, shortwave_radiation: values }) {
  const missing = new Set(time.filter((_, i) => values[i] === null).map((t) => t.slice(0, 10)));
  return time.flatMap((text, i) =>
    missing.has(text.slice(0, 10)) ? [] : [{ valid_time_utc: `${text}:00Z`, actual_ghi: values[i] }],
  );
}

function score(rows) {
  if (!rows.length) return null;
  const mean = (value) => rows.reduce((sum, row) => sum + value(row), 0) / rows.length;
  const raw = mean((row) => Math.abs(row.raw - row.actual));
  const corrected = mean((row) => Math.abs(row.corrected - row.actual));
  const days = rows.map((row) => wibDay(row.time)).sort();
  return {
    forecasts: rows.length,
    days: new Set(days).size,
    first_day: days[0],
    last_day: days.at(-1),
    raw_mae: raw,
    corrected_mae: corrected,
    improvement_pct: 100 * (1 - corrected / raw),
    raw_bias: mean((row) => row.raw - row.actual),
    corrected_bias: mean((row) => row.corrected - row.actual),
  };
}

export function buildReport(saved, era5, now) {
  const actual = new Map(era5.map((row) => [row.valid_time_utc, Number(row.actual_ghi)]));
  const scored = saved
    .filter((row) => actual.has(row.valid_time_utc))
    .map((row) => ({
      time: Date.parse(row.valid_time_utc),
      raw: Number(row.raw_ghi),
      corrected: Number(row.corrected_ghi),
      actual: actual.get(row.valid_time_utc),
    }));
  const latest = Math.max(...scored.map((row) => row.time));
  return {
    updated_at_utc: iso(now),
    saving_since: saved.length ? wibDay(Date.parse(saved[0].saved_at_utc)) : null,
    saved_forecasts: saved.length,
    waiting_for_era5: saved.length - scored.length,
    overall: score(scored),
    last_30_days: score(scored.filter((row) => row.time > latest - 30 * DAY)),
  };
}

async function saveForecast(folder, now) {
  const [{ info, forest }, { run, rows }] = await Promise.all([loadModel(DEMO), latestForecast(now)]);
  const path = join(folder, "forecasts.csv");
  const saved = readCsv(path);
  const model = `${info.config}@${info.dvc_forecast_md5.slice(0, 8)}`;
  const added = unsaved(saved, run, correct(forest, info.features, rows), model, now);
  writeCsv(path, FORECAST_COLUMNS, [...saved, ...added]);
  console.log(`Run ${iso(run)}: ${added.length} new forecasts saved, ${saved.length} before.`);
}

async function updateEra5(folder, now) {
  const path = join(folder, "era5.csv");
  const known = readCsv(path);
  const have = new Set(known.map((row) => row.valid_time_utc.slice(0, 10)));
  const wanted = [
    ...new Set(readCsv(join(folder, "forecasts.csv")).map((row) => row.valid_time_utc.slice(0, 10))),
  ].filter((date) => !have.has(date) && date <= day(now - 5 * DAY));
  if (!wanted.length) return console.log("ERA5: no saved forecast is old enough to be scored yet.");
  wanted.sort();
  const query = new URLSearchParams({
    latitude: -7.9666,
    longitude: 112.6326,
    start_date: wanted[0],
    end_date: wanted.at(-1),
    hourly: "shortwave_radiation",
    models: "era5",
    timezone: "GMT",
  });
  const response = await fetch(`${ERA5_URL}?${query}`, { signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw new Error(`ERA5 request failed with HTTP ${response.status}.`);
  const added = completeDays((await response.json()).hourly).filter((row) =>
    wanted.includes(row.valid_time_utc.slice(0, 10)),
  );
  const all = [...known, ...added].sort((a, b) => (a.valid_time_utc < b.valid_time_utc ? -1 : 1));
  writeCsv(path, ERA5_COLUMNS, all);
  console.log(`ERA5: ${added.length / 24} of ${wanted.length} waiting days were published.`);
}

export async function main(folder, now = Date.now()) {
  // A failed download must not stop the other steps; the next scheduled run catches up.
  for (const step of [saveForecast, updateEra5]) {
    try {
      await step(folder, now);
    } catch (error) {
      console.error(`${step.name}: ${error.message}`);
      process.exitCode = 1;
    }
  }
  const saved = readCsv(join(folder, "forecasts.csv"));
  const report = buildReport(saved, readCsv(join(folder, "era5.csv")), now);
  writeFileSync(join(folder, "report.json"), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) await main(process.argv[2]);
