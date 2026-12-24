// Fetch the latest ECMWF run for Malang and correct its solar radiation forecast.
// The random forest runs in the visitor's browser; no server is involved.

const API_URL = "https://single-runs-api.open-meteo.com/v1/forecast";
const LATITUDE = -7.9666;
const LONGITUDE = 112.6326;
const MAX_LEAD_HOURS = 24;
const HOUR = 3600e3;
const WIB = 7 * HOUR;
const HOURLY = [
  "temperature_2m",
  "relative_humidity_2m",
  "precipitation",
  "cloud_cover",
  "pressure_msl",
  "wind_speed_10m",
  "wind_direction_10m",
  "shortwave_radiation",
  "is_day",
];

// Times are shown in WIB (UTC+7) whatever the visitor's own time zone is.
export const toWib = (time) => new Date(time + WIB);

/** Read the file written by tools/export_demo_model.py. */
export function parseForest(buffer) {
  const count = new Uint32Array(buffer, 0, 1)[0];
  const sizes = new Uint32Array(buffer, 4, count);
  const nodes = sizes.reduce((total, size) => total + size, 0);
  let offset = 4 * (1 + count);
  const number = new Float32Array(buffer, offset, nodes);
  offset += 4 * nodes;
  const right = new Uint16Array(buffer, offset, nodes);
  offset += 2 * nodes;
  const feature = new Int8Array(buffer, offset, nodes);
  return { sizes, number, right, feature };
}

/** Mean of all trees. The left child of a node is always the next node. */
export function predict(forest, row) {
  const values = Float32Array.from(row);
  let start = 0;
  let sum = 0;
  for (const size of forest.sizes) {
    let node = 0;
    let feature = forest.feature[start];
    while (feature >= 0) {
      const goLeft = values[feature] <= forest.number[start + node];
      node = goLeft ? node + 1 : forest.right[start + node];
      feature = forest.feature[start + node];
    }
    sum += forest.number[start + node];
    start += size;
  }
  return sum / forest.sizes.length;
}

/** The same features as src/data/preprocess.py, for leads +1 to +24 hours. */
export function buildRows(hourly, run) {
  const rows = [];
  hourly.time.forEach((text, i) => {
    const time = Date.parse(`${text}:00Z`);
    const lead = (time - run) / HOUR;
    const values = Object.fromEntries(HOURLY.map((name) => [name, hourly[name][i]]));
    const complete = Object.values(values).every((value) => value !== null);
    if (lead < 1 || lead > MAX_LEAD_HOURS || !complete) return;
    const local = toWib(time);
    const hour = local.getUTCHours() + local.getUTCMinutes() / 60;
    const day = Math.floor((local - Date.UTC(local.getUTCFullYear(), 0, 1)) / (24 * HOUR)) + 1;
    const wind = (values.wind_direction_10m * Math.PI) / 180;
    rows.push({
      ...values,
      time,
      raw_ghi_forecast: values.shortwave_radiation,
      lead_time_hour: lead,
      hour_sin: Math.sin((2 * Math.PI * hour) / 24),
      hour_cos: Math.cos((2 * Math.PI * hour) / 24),
      day_of_year_sin: Math.sin((2 * Math.PI * day) / 365.25),
      day_of_year_cos: Math.cos((2 * Math.PI * day) / 365.25),
      wind_dir_sin: Math.sin(wind),
      wind_dir_cos: Math.cos(wind),
    });
  });
  return rows;
}

/** Add the corrected forecast. The model only learned daylight hours, so nights stay raw. */
export function correct(forest, features, rows) {
  return rows.map((row) => {
    const raw = row.raw_ghi_forecast;
    const residual = row.is_day === 1 ? predict(forest, features.map((name) => row[name])) : 0;
    return { ...row, corrected: Math.max(0, raw + residual) };
  });
}

/** Drop the hours that have passed. Each value covers the hour before its time. */
export const upcoming = (rows, now) => rows.filter((row) => row.time > now);

/** Recent 00/06/12/18 UTC cycles, newest first. No run is published within four hours. */
export function candidateRuns(now, count = 5) {
  const latest = Math.floor((now - 4 * HOUR) / (6 * HOUR)) * 6 * HOUR;
  return Array.from({ length: count }, (_, i) => latest - i * 6 * HOUR);
}

async function fetchRun(run) {
  const query = new URLSearchParams({
    latitude: LATITUDE,
    longitude: LONGITUDE,
    models: "ecmwf_ifs",
    run: new Date(run).toISOString().slice(0, 16),
    hourly: HOURLY.join(","),
    forecast_hours: MAX_LEAD_HOURS + 1,
    timezone: "GMT",
  });
  for (let attempt = 0; attempt < 3; attempt++) {
    if (attempt) await new Promise((resolve) => setTimeout(resolve, 1000 * attempt));
    try {
      const response = await fetch(`${API_URL}?${query}`, { signal: AbortSignal.timeout(20000) });
      if (response.ok) return (await response.json()).hourly;
      if (response.status === 400) return null; // Not published yet.
    } catch {
      // Network error or timeout: try again.
    }
  }
  throw new Error("The weather service did not respond.");
}

export async function latestForecast(now = Date.now(), fetcher = fetchRun) {
  for (const run of candidateRuns(now)) {
    const hourly = await fetcher(run);
    const rows = hourly ? buildRows(hourly, run) : [];
    if (rows.length === MAX_LEAD_HOURS) return { run, rows };
  }
  throw new Error("No complete ECMWF run is available right now.");
}

export async function loadModel(base = ".") {
  const [info, packed] = await Promise.all([
    fetch(`${base}/model_info.json`).then((response) => response.json()),
    fetch(`${base}/model.bin.gz`).then((response) => {
      if (!response.ok) throw new Error("The model file could not be loaded.");
      return response.blob();
    }),
  ]);
  // Some hosts already unpack .gz files, so check the gzip signature first.
  const head = new Uint8Array(await packed.slice(0, 2).arrayBuffer());
  const gzipped = head[0] === 0x1f && head[1] === 0x8b;
  const stream = gzipped
    ? packed.stream().pipeThrough(new DecompressionStream("gzip"))
    : packed.stream();
  return { info, forest: parseForest(await new Response(stream).arrayBuffer()) };
}
