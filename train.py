"""Train, choose an operating threshold, evaluate once, and write a local artifact."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, fbeta_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from artifact import SCHEMA_VERSION, scores, write_artifact
from data import FEATURES, WINDOW, demo_batch, events, labeled_events
from monitor import fit_monitor, monitor

SPLITS = {"train": (20_000, 101), "validation": (6_000, 102), "holdout": (8_000, 103)}
MONITOR_SPLITS = {
    "reference": (10_000, 111), "calibration": (WINDOW * 200, 112),
    "stable_check": (WINDOW * 100, 113), "shifted_check": (WINDOW * 100, 114),
}


def choose_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, cuts = precision_recall_curve(y, score)
    numerator = 5 * precision[:-1] * recall[:-1]
    denominator = 4 * precision[:-1] + recall[:-1]
    f2 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    return float(cuts[np.flatnonzero(f2 == np.max(f2))[-1]])


def evaluate(y: np.ndarray, score: np.ndarray, cutoff: float) -> dict:
    pred = score >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "score_threshold": cutoff, "flag_rate": float(pred.mean()),
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def drift_check(config: dict, partition: str, *, shifted: bool = False) -> dict:
    batches = events(*MONITOR_SPLITS[partition], shifted=shifted).reshape(-1, WINDOW, len(FEATURES))
    hits = sum(monitor(batch, config)["alert"] for batch in batches)
    return {"alerts": hits, "windows": len(batches), "alert_rate": hits / len(batches)}


def train(path: Path) -> dict:
    x_train, y_train = labeled_events(*SPLITS["train"])
    x_valid, y_valid = labeled_events(*SPLITS["validation"])
    x_test, y_test = labeled_events(*SPLITS["holdout"])
    scaler = StandardScaler().fit(x_train)
    lr = LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=300, C=1.0)
    lr.fit(scaler.transform(x_train), y_train)
    model = {
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
    }
    # Validate portable inference math against sklearn before exporting.
    np.testing.assert_allclose(scores(x_valid, model), lr.predict_proba(scaler.transform(x_valid))[:, 1])
    model["threshold"] = choose_threshold(y_valid, scores(x_valid, model))
    config = fit_monitor(
        events(*MONITOR_SPLITS["reference"]),
        events(*MONITOR_SPLITS["calibration"]),
        alpha=0.05,
    )
    report = {
        "holdout": evaluate(y_test, scores(x_test, model), model["threshold"]),
        "monitor_checks": {
            "stable": drift_check(config, "stable_check"),
            "shifted": drift_check(config, "shifted_check", shifted=True),
        },
        "demo_batches": {
            name: {"alert": result["alert"], "flagged_features": [
                row["feature"] for row in result["features"] if row["alert"]
            ]}
            for name in ("stable", "shifted")
            for result in [monitor(demo_batch(name), config)]
        },
    }
    body = {
        "schema_version": SCHEMA_VERSION,
        "model_version": "synthetic-reconciliation-logistic-v1",
        "features": list(FEATURES),
        "sources": {
            "generator": "synthetic-reconciliation-v1",
            "ml_splits_rows_and_seed": SPLITS, "monitor_splits_rows_and_seed": MONITOR_SPLITS,
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
            "threshold_selection": "maximize validation F2; highest threshold breaks ties",
        },
        "model": model,
        "monitor": config,
        "report": report,
    }
    digest = write_artifact(path, body)
    return {**report, "artifact_sha256": digest, "monitor_psi_threshold": config["psi_threshold"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/model.json"))
    args = parser.parse_args()
    print(json.dumps(train(args.output), indent=2))


if __name__ == "__main__":
    main()
