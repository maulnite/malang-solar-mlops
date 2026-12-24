import { correct, latestForecast, loadModel, toWib, upcoming } from "./forecast.js";
import { REPORT_URL, describeReport } from "./scorecard.js";

const HOUR = 3600e3;
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const $ = (id) => document.getElementById(id);
const pad = (value) => String(value).padStart(2, "0");
const clock = (time) => `${pad(toWib(time).getUTCHours())}:00`;
const date = (time) => `${toWib(time).getUTCDate()} ${MONTHS[toWib(time).getUTCMonth()]}`;
const NS = "http://www.w3.org/2000/svg";

function svg(name, attributes, parent, text) {
  const element = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

function drawChart(rows) {
  const root = $("chart");
  const width = root.clientWidth;
  const height = width < 560 ? 300 : 360;
  const box = { left: 44, right: width - 12, top: 12, bottom: height - 44 };
  const [first, last] = [rows[0].time, rows.at(-1).time];
  const highest = Math.max(...rows.flatMap((row) => [row.raw_ghi_forecast, row.corrected]), 200);
  const limit = Math.ceil(highest / 200) * 200;
  const x = (time) => box.left + ((time - first) / (last - first)) * (box.right - box.left);
  const y = (value) => box.bottom - (value / limit) * (box.bottom - box.top);

  root.replaceChildren();
  const chart = svg("svg", { width, height, role: "img" }, root);
  chart.setAttribute("aria-label", "Raw and corrected solar radiation for the next hours");
  for (let value = 0; value <= limit; value += 200) {
    svg("line", { x1: box.left, x2: box.right, y1: y(value), y2: y(value), class: "grid" }, chart);
    svg("text", { x: box.left - 8, y: y(value) + 4, "text-anchor": "end" }, chart, value);
  }
  const step = width < 560 ? 6 : 3;
  let labelled = null;
  for (const { time } of rows) {
    if (toWib(time).getUTCHours() % step) continue;
    const anchor = x(time) > box.right - 20 ? "end" : "middle";
    const place = { x: x(time), "text-anchor": anchor };
    svg("text", { ...place, y: box.bottom + 20 }, chart, clock(time));
    if (date(time) !== labelled) {
      labelled = date(time);
      svg("text", { ...place, y: box.bottom + 37 }, chart, labelled);
    }
  }
  for (const [key, name] of [["raw_ghi_forecast", "raw"], ["corrected", "corrected"]]) {
    const points = rows.map((row) => `${x(row.time)},${y(row[key])}`).join(" ");
    svg("polyline", { points, class: `series ${name}` }, chart);
  }

  const cursor = svg("line", { y1: box.top, y2: box.bottom, class: "cursor", hidden: "" }, chart);
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  root.append(tip);
  const hide = () => {
    cursor.setAttribute("hidden", "");
    tip.hidden = true;
  };
  chart.onpointerleave = hide;
  chart.onpointerdown = chart.onpointermove = (event) => {
    const position = event.clientX - chart.getBoundingClientRect().left;
    const share = (position - box.left) / (box.right - box.left);
    const index = Math.min(rows.length - 1, Math.max(0, Math.round(share * (rows.length - 1))));
    const row = rows[index];
    cursor.removeAttribute("hidden");
    cursor.setAttribute("x1", x(row.time));
    cursor.setAttribute("x2", x(row.time));
    tip.innerHTML =
      `<strong>${date(row.time)}, ${clock(row.time)} WIB</strong>` +
      `<span><i class="key raw"></i>Raw: ${Math.round(row.raw_ghi_forecast)} W/m²</span>` +
      `<span><i class="key corrected"></i>Corrected: ${Math.round(row.corrected)} W/m²</span>`;
    tip.hidden = false;
    const right = x(row.time) > width / 2;
    tip.style.left = `${Math.max(0, x(row.time) + (right ? -12 - tip.offsetWidth : 12))}px`;
  };
}

function showNumbers(run, rows, now) {
  const total = (key) => (rows.reduce((sum, row) => sum + row[key], 0) / 1000).toFixed(1);
  const peak = rows.reduce((best, row) => (row.corrected > best.corrected ? row : best));
  const age = Math.round((now - run) / HOUR);
  $("energy-label").textContent = `Energy over the next ${rows.length} hours`;
  $("energy").textContent = `${total("corrected")} kWh/m²`;
  $("energy-raw").textContent = `Raw forecast: ${total("raw_ghi_forecast")}`;
  $("peak").textContent = `${Math.round(peak.corrected)} W/m²`;
  $("peak-time").textContent = `${date(peak.time)}, ${clock(peak.time)} WIB`;
  $("run").textContent = `${date(run)}, ${clock(run)} WIB`;
  $("run-age").textContent = `Started ${age} hours ago`;
  $("rows").replaceChildren(
    ...rows.map((row) => {
      const line = document.createElement("tr");
      const cells = [row.raw_ghi_forecast, row.corrected, row.cloud_cover].map(Math.round);
      for (const text of [`${date(row.time)}, ${clock(row.time)}`, ...cells]) {
        line.insertCell().textContent = text;
      }
      return line;
    }),
  );
}

function showAccuracy(info) {
  $("accuracy").innerHTML =
    `On ${info.validation_rows.toLocaleString("en-US")} daylight forecasts from June to December ` +
    `2026, the average error was <strong>${info.corrected_mae.toFixed(1)} W/m²</strong> after ` +
    `correction and ${info.raw_mae.toFixed(1)} W/m² before it, ` +
    `<strong>${Math.round(info.improvement_pct)}% lower</strong>. A single hour can still be off ` +
    `by much more, especially around midday when clouds are hard to predict.`;
}

async function showScorecard() {
  try {
    const response = await fetch(REPORT_URL, { signal: AbortSignal.timeout(20000) });
    const text = response.ok ? describeReport(await response.json()) : null;
    if (!text) return;
    $("scorecard").textContent = text;
    $("scorecard-section").hidden = false;
  } catch {
    // The forecast is still useful without the scorecard.
  }
}

async function main() {
  const [model, forecast] = await Promise.allSettled([loadModel(), latestForecast()]);
  if (model.status === "fulfilled") showAccuracy(model.value.info);
  const now = Date.now();
  const ahead = forecast.status === "fulfilled" ? upcoming(forecast.value.rows, now) : [];
  if (model.status === "rejected" || ahead.length < 2) {
    $("status").textContent =
      model.status === "rejected"
        ? "The model could not be loaded. Please reload the page."
        : "The latest forecast could not be loaded from Open-Meteo. Please try again in a few minutes.";
    return;
  }
  const { forest, info } = model.value;
  const rows = correct(forest, info.features, ahead);
  $("status").hidden = true;
  $("result").hidden = false;
  showNumbers(forecast.value.run, rows, now);
  new ResizeObserver(() => drawChart(rows)).observe($("chart"));
}

main();
showScorecard();
