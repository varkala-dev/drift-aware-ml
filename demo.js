const byId = id => document.getElementById(id);
const percent = value => (100 * value).toFixed(1) + "%";
const number = value => value.toFixed(3);
const names = {
  amount_units: "Amount",
  account_age_days: "Account age",
  events_last_day: "Daily events",
  quality_index: "Quality index"
};

async function asJson(path, options) {
  if (typeof replay !== 'undefined') {
    if (Object.hasOwn(replay, path)) return replay[path];
    throw new Error('Live API not available in the replay');
  }
  const response = await fetch(path, options);
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

async function showCard() {
  try {
    const data = await asJson("/model-card");
    const h = data.report.holdout;
    const stable = data.report.monitor_checks.stable;
    const shifted = data.report.monitor_checks.shifted;
    byId("holdout-copy").textContent = h.rows.toLocaleString() + " untouched holdout rows · " +
      percent(h.prevalence) + " positive · threshold selected on validation, not holdout";
    byId("ap").textContent = number(h.average_precision);
    byId("auc").textContent = number(h.roc_auc);
    byId("precision").textContent = percent(h.precision);
    byId("recall").textContent = percent(h.recall);
    byId("window-checks").textContent = "Independent synthetic check: " + stable.alerts + "/" + stable.windows +
      " stable windows alerted; " + shifted.alerts + "/" + shifted.windows + " shifted windows alerted.";
    byId("artifact").textContent = data.model_version + " · SHA-256 " + data.artifact_sha256.slice(0, 12) +
      " · Synthetic data only.";
  } catch (error) {
    byId("holdout-copy").textContent = "Holdout report unavailable (" + error.message + ").";
  }
}

let selection = 0;
async function showBatch(scenario) {
  const requestNumber = ++selection;
  const status = byId("monitor-status");
  status.textContent = "Checking " + scenario + " batch…";
  status.className = "status";
  byId("psi-results").replaceChildren();
  byId("threshold").textContent = "";
  for (const name of ["stable", "shifted"]) {
    byId(name).setAttribute("aria-pressed", String(name === scenario));
  }
  try {
    const batch = await asJson("/demo/batches/" + scenario);
    if (requestNumber !== selection) return;
    const flagged = batch.features.filter(row => row.alert).map(row => names[row.feature]);
    status.textContent = batch.alert ? "Alert: " + flagged.join(" and ") + " shifted." : "No drift alert for this batch.";
    if (batch.alert) status.classList.add("warning");
    byId("threshold").textContent = "Threshold: " + number(batch.psi_threshold);
    const scaled = psi => Math.log1p(20 * Math.max(0, psi)) / Math.log1p(20 * 4);
    for (const row of batch.features) {
      const item = document.createElement("li");
      item.className = "psi-row";
      const label = document.createElement("span");
      label.textContent = names[row.feature];
      const track = document.createElement("span");
      track.className = "track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.className = row.alert ? "fill warning" : "fill";
      fill.style.width = percent(scaled(row.psi));
      const marker = document.createElement("span");
      marker.className = "marker";
      marker.style.left = percent(scaled(batch.psi_threshold));
      track.append(fill, marker);
      const value = document.createElement("strong");
      value.textContent = number(row.psi);
      item.append(label, track, value);
      byId("psi-results").append(item);
    }
  } catch (error) {
    if (requestNumber === selection) status.textContent = "Batch request failed (" + error.message + ").";
  }
}

for (const scenario of ["stable", "shifted"]) {
  byId(scenario).addEventListener("click", () => showBatch(scenario));
}
byId("score-form")?.addEventListener("submit", async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const result = byId("score-result");
  const values = Object.fromEntries([...new FormData(form)].map(([name, value]) => [name, Number(value)]));
  button.disabled = true;
  result.textContent = "Scoring…";
  try {
    const response = await asJson("/predict", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(values)
    });
    result.textContent = (response.flag_for_review ? "Flagged for review" : "Not flagged") +
      " · score " + number(response.review_score) + " · threshold " + number(response.threshold);
  } catch (error) {
    result.textContent = "Could not score the event (" + error.message + "). Check the inputs and try again.";
  } finally {
    button.disabled = false;
  }
});
showCard();
showBatch("stable");
