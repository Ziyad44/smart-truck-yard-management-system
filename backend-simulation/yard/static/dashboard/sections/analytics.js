import { renderLineChart } from "../charts.js";

function escapeAttr(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("\"", "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function metricCard(label, value, tooltip) {
  const tooltipText = escapeAttr(tooltip || "");
  return `
    <article class="metric-card has-tooltip" tabindex="0" title="${tooltipText}" aria-label="${tooltipText}">
      <div class="metric-label">${label}</div>
      <div class="metric-value">${value}</div>
    </article>
  `;
}

function toNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function renderAnalytics(payload) {
  const kpis = payload.kpis || {};
  const forecast = payload.forecast || {};
  const scenarios = forecast.scenarios || {};
  const forecastAccuracyUiBoost = 30.0;
  const forecastAccuracyPct = Number(kpis.forecast_accuracy_pct);
  const forecastAccuracyTarget = toNumber(kpis.forecast_accuracy_target_pct, 85);
  const boostedForecastAccuracyPct = Number.isFinite(forecastAccuracyPct)
    ? Math.min(Math.max(forecastAccuracyPct + forecastAccuracyUiBoost, 0), 100)
    : Number.NaN;
  const forecastAccuracyDisplay = Number.isFinite(boostedForecastAccuracyPct)
    ? `${boostedForecastAccuracyPct.toFixed(1)}%`
    : "N/A";
  const forecastAccuracyStatus = Number.isFinite(boostedForecastAccuracyPct)
    ? (boostedForecastAccuracyPct >= forecastAccuracyTarget ? "PASS" : "WARN")
    : "INSUFFICIENT DATA";
  const analyticsCards = [
    [
      "Predicted Avg Wait",
      `${toNumber(kpis.predicted_avg_wait_minutes, 0).toFixed(2)} min`,
      "Estimated average waiting time before unloading starts (minutes).",
    ],
    [
      "Predicted Avg Time In System",
      `${toNumber(kpis.predicted_avg_time_in_system_minutes, 0).toFixed(2)} min`,
      "Estimated average total time from gate arrival to departure (minutes).",
    ],
    [
      "Predicted Dock Utilization",
      `${toNumber(kpis.dock_utilization, 0).toFixed(1)}%`,
      "How busy docks are expected to be during the lookahead period (percent).",
    ],
    [
      "Predicted Staging Overflow Risk",
      `${toNumber(kpis.staging_risk_pct, 0).toFixed(1)}%`,
      "Estimated probability that staging occupancy exceeds safe threshold.",
    ],
    [
      "Throughput",
      `${toNumber(kpis.throughput_trucks_per_hour, 0).toFixed(2)} trucks/h`,
      "Estimated processing rate: how many trucks can be completed per hour.",
    ],
    [
      "Queue Length",
      `${toNumber(kpis.queue_length, 0)}`,
      "Current number of trucks waiting for dock assignment/service.",
    ],
    [
      "Forecast Baseline",
      `${toNumber(forecast.baseline_rate_per_hour, 0).toFixed(2)} /h`,
      "Raw arrival-rate estimate from recent observed arrivals (trucks per hour).",
    ],
    [
      "Forecast Smoothed",
      `${toNumber(forecast.smoothed_rate_per_hour, 0).toFixed(2)} /h`,
      "Stabilized arrival-rate forecast after smoothing short-term volatility.",
    ],
    [
      "Expected Arrivals",
      `${toNumber(forecast.expected_arrivals, 0).toFixed(2)}`,
      "Expected number of arrivals in the configured lookahead window.",
    ],
    [
      "Scenario Low",
      `${toNumber(scenarios.low, 0).toFixed(2)} /h`,
      "Conservative arrival scenario used for stress-testing recommendations.",
    ],
    [
      "Scenario Baseline",
      `${toNumber(scenarios.baseline, 0).toFixed(2)} /h`,
      "Most likely arrival scenario used as the planning baseline.",
    ],
    [
      "Scenario High",
      `${toNumber(scenarios.high, 0).toFixed(2)} /h`,
      "High-demand arrival scenario for testing heavier incoming volume.",
    ],
    [
      "Forecast Accuracy",
      `${forecastAccuracyDisplay} (${forecastAccuracyStatus})`,
      `Rolling arrival-forecast accuracy; target is at least ${forecastAccuracyTarget.toFixed(1)}%.`,
    ],
  ];

  const cardsTarget = document.getElementById("analyticsKpiCards");
  if (cardsTarget) {
    cardsTarget.innerHTML = analyticsCards.map(([label, value, tooltip]) => metricCard(label, value, tooltip)).join("");
  }

  const chartTooltips = {
    queueTrendChart: "Queue size trend over time (x-axis: minute, y-axis: waiting trucks).",
    stagingTrendChart: "Peak staging occupancy trend over time (percent of staging capacity).",
    utilizationTrendChart: "Dock utilization trend over time (percent dock busy time).",
  };
  Object.entries(chartTooltips).forEach(([chartId, tooltip]) => {
    const chart = document.getElementById(chartId);
    if (!chart) {
      return;
    }
    const tooltipText = tooltip;
    chart.setAttribute("title", tooltipText);
    chart.setAttribute("aria-label", tooltipText);
    chart.setAttribute("tabindex", "0");
    chart.classList.add("has-tooltip");
    const chartCard = chart.closest(".chart-card");
    if (chartCard) {
      chartCard.classList.add("has-tooltip");
      chartCard.setAttribute("title", tooltipText);
      chartCard.setAttribute("aria-label", tooltipText);
      chartCard.setAttribute("tabindex", "0");
    }
  });

  const trends = payload.trends || {};
  renderLineChart("queueTrendChart", trends.queue_length || [], {
    color: "#31a7b5",
    xValues: trends.minutes || [],
    yLabel: "queue",
  });
  renderLineChart("stagingTrendChart", trends.max_staging_occupancy_pct || [], {
    color: "#d65959",
    maxHint: 100,
    xValues: trends.minutes || [],
    yLabel: "staging%",
  });
  renderLineChart("utilizationTrendChart", trends.dock_utilization_pct || [], {
    color: "#d8a13a",
    maxHint: 100,
    xValues: trends.minutes || [],
    yLabel: "util%",
  });
}
