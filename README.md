# Drift-Aware ML

A small MLOps project for a fictional reconciliation queue. It trains a review-scoring model, evaluates it on data held back from training and threshold selection, serves the model over a typed API, and checks whether new, unlabeled inputs look different from a stable reference.

All events are generated locally. This is not a fraud detector, a calibrated probability model, or a system for live decisions.

## Preview without installing

Open `index.html` in a browser to compare the saved outputs from the seeded stable and shifted batches. This is a **prerecorded** replay and works offline. To regenerate it after training, run `python export_preview.py`.

## Run the live demo

Use Python 3.11 or 3.12. On macOS or Linux, from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [the local demo](http://127.0.0.1:8000/). Click **Stable batch**, then **Shifted batch**. The two buttons run the same monitor on separate 256-row batches. Try **Score this event** with the default values, then lower the quality index from `0.68` to `0.02`. These are live calls to your local API, not a hosted service or a pre-recorded result.

In a second shell from the repo root:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/model-card
curl -fsS -H 'Content-Type: application/json' \
  --data @sample-event.json http://127.0.0.1:8000/predict
curl -fsS http://127.0.0.1:8000/demo/batches/shifted
```

[OpenAPI docs](http://127.0.0.1:8000/docs) describe the input schema. `POST /monitor` accepts `{"rows": [...]}` with exactly 256 events in the same feature schema as `/predict`. It takes no labels. Both endpoints reject out-of-range values, unknown fields, and invalid types with HTTP 422. Use `DRIFT_ARTIFACT=/path/to/model.json` to select a non-default artifact at server startup.

## What each path does

```text
Seeded labeled events
  ├── train      → fitted scaler and class-weighted logistic model
  ├── validation → F2-based score cutoff
  └── holdout    → untouched evaluation report

Unlabeled synthetic events
  ├── stable reference   → fixed-bin proportions per feature
  ├── stable calibration → window-level PSI threshold
  └── fresh windows      → stable / shifted alert check

Scorer + monitor reference + report
  → versioned JSON artifact → FastAPI → local demo
```

- **Training.** Fit the scaler and class-weighted logistic regression on 20,000 rows. On a separate 6,000 rows, choose the highest cutoff that maximizes F2, which favors recall over precision. Use the 8,000-row holdout only for the final report. The online scorer uses exported coefficients and scaling parameters; training checks parity with scikit-learn before saving.
- **Monitoring.** Build quantile buckets from a new stable reference with 10,000 rows. Collapse duplicate cut points and smooth empty bins. Compute Population Stability Index (PSI) on each feature of an unlabeled batch; a larger PSI means a larger difference from the reference. Calibrate against the **maximum** feature PSI of each of 200 independent stable windows, using the order statistic for a 5% nominal window alert rate under the same data process. Calibrating the maximum accounts for checking several features at once. Then test on separate stable and deliberately shifted windows.
- **Provenance.** The artifact includes a versioned schema, named features in model order, seed/split metadata, NumPy/SciPy/scikit-learn versions, and a content digest. The API checks the digest on startup and exposes it with outputs. JSON avoids executable deserialization; the digest detects content changes but does not authenticate the publisher.

## Measured in one seeded run

| Holdout (8,000 rows) | Result |
|---|---:|
| Positive class prevalence | 2.85% |
| Average precision (random ranking baseline ≈ prevalence) | 0.137 |
| ROC AUC | 0.810 |
| Precision at the selected cutoff | 12.24% |
| Recall at the selected cutoff | 48.25% |
| F2 at the selected cutoff | 0.304 |
| Flag rate | 11.24% |

The model caught 110 of 228 positives and flagged 789 negatives. The false alerts are a practical limitation even in this controlled toy problem. Average precision is more informative here than headline accuracy because the positive class is rare.

- **Fresh stable windows:** 7 of 100 alerted, not zero and not exactly the nominal 5%.
- **Fresh windows with a deliberately large shift:** 100 of 100 alerted. The interactive shifted example crosses the cutoff for amount and quality index.
- **Example monitor threshold:** 0.0819 PSI. The threshold is for 256-row windows and is not a universal PSI cutoff.

[Exact measured output](measured-results.json), including the confusion matrix and artifact digest. Repeated runs in the same environment reproduce the report. Tiny differences in floating-point results and therefore the digest can occur across platforms.

## What this does not establish

A distribution alert does not establish accuracy loss, cause, or a need to retrain. This monitor can miss shifts in feature relationships and changes in the label process when feature histograms stay flat. The nominal calibration does not apply when windows overlap or traffic is seasonal, dependent, or drawn from a new stable process. Because class balancing changes the meaning of the raw score, it is not a calibrated probability. The demo has no auth, persistent event storage, alert routing, scheduled checks, or deployment configuration. Keep it local and use the seeded data.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -v
```

Tests cover repeated training, threshold selection, inference parity, digest integrity, holdout reporting, stable/shifted drift, and validated API and demo routes. Run the test command locally with Python 3.11 or 3.12.

`data.py` generates events; `train.py` fits and evaluates; `monitor.py` checks unlabeled windows; `artifact.py` reads, verifies, and uses the scorer; `api.py` and Dashboard assets serve the API and demo.
