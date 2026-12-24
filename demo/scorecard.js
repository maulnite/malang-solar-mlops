// Describe the report that .github/workflows/scorecard.yml writes four times a day.

export const REPORT_URL =
  "https://raw.githubusercontent.com/maulnite/malang-solar-mlops/scorecard/report.json";

const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const FIRST_RESULTS_DAYS = 7;

function formatDay(text, extraDays = 0) {
  const date = new Date(Date.parse(text) + extraDays * 24 * 3600e3);
  return `${date.getUTCDate()} ${MONTHS[date.getUTCMonth()]} ${date.getUTCFullYear()}`;
}

function describeScore(score) {
  const change = Math.round(Math.abs(score.improvement_pct));
  const direction = score.improvement_pct >= 0 ? "lower" : "higher";
  return (
    `${score.corrected_mae.toFixed(1)} W/m² after correction and ` +
    `${score.raw_mae.toFixed(1)} W/m² before it, ${change}% ${direction}`
  );
}

/** Two or three plain sentences, also when there is nothing to report or the model did worse. */
export function describeReport(report) {
  if (!report.saving_since) return null;
  const start =
    `Since ${formatDay(report.saving_since)}, every new forecast is saved before the hour ` +
    `happens and scored about a week later, when ERA5 is published.`;
  const { overall, last_30_days: recent } = report;
  if (!overall) {
    const expected = formatDay(report.saving_since, FIRST_RESULTS_DAYS);
    const count = `${report.saved_forecasts} hourly forecasts are waiting`;
    return `${start} ${count}; the first results are expected around ${expected}.`;
  }
  const count = overall.forecasts.toLocaleString("en-US");
  const period = `${count} forecasts for ${overall.days} days up to ${formatDay(overall.last_day)}`;
  const result = `On ${period}, the average error was ${describeScore(overall)}.`;
  if (overall.days < 30) return `${start} ${result} That is still a short period, so expect it to change.`;
  return `${start} ${result} Over the last 30 days it was ${describeScore(recent)}.`;
}
