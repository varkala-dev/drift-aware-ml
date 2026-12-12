"""Population Stability Index with an empirical, window-level alert threshold."""

import numpy as np

from data import FEATURES, WINDOW


def proportions(values: np.ndarray, cutpoints: list[float]) -> np.ndarray:
    indexes = np.searchsorted(cutpoints, values, side="right")
    counts = np.bincount(indexes, minlength=len(cutpoints) + 1)
    # Half-count pseudocount keeps log-ratios finite in empty bins.
    return (counts + 0.5) / (len(values) + 0.5 * len(counts))


def psi(reference: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sum((actual - reference) * np.log(actual / reference)))


def fit_monitor(reference: np.ndarray, calibration: np.ndarray, *, alpha: float) -> dict:
    if len(calibration) % WINDOW or not 0 < alpha < 1:
        raise ValueError("calibration must contain complete windows and alpha must be in (0,1)")
    if len(calibration) // WINDOW < 1 / alpha:
        raise ValueError("not enough calibration windows for the requested alpha")
    profiles = {}
    for i, name in enumerate(FEATURES):
        column = reference[:, i]
        cuts = np.unique(np.quantile(column, np.arange(1, 10) / 10))
        cuts = cuts[(cuts > column.min()) & (cuts < column.max())].tolist()
        profiles[name] = {
            "cutpoints": cuts,
            "reference": proportions(column, cuts).tolist(),
        }
    scores = [
        max(psi(np.array(p["reference"]), proportions(batch[:, i], p["cutpoints"]))
            for i, p in enumerate(profiles.values()))
        for batch in calibration.reshape(-1, WINDOW, len(FEATURES))
    ]
    # Split-conformal style order statistic on independent stable windows.
    # Strict ">" below makes ties conservative. The nominal error is window-level.
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    limit = float(np.sort(scores)[rank - 1])
    return {
        "window_size": WINDOW,
        "calibration_windows": len(scores),
        "nominal_window_alert_rate": alpha,
        "psi_threshold": limit,
        "profiles": profiles,
    }


def monitor(batch: np.ndarray, config: dict) -> dict:
    window_size = config["window_size"]
    if batch.shape != (window_size, len(FEATURES)) or not np.isfinite(batch).all():
        raise ValueError(f"expected {window_size} rows of finite features")
    records = []
    threshold = config["psi_threshold"]
    for i, name in enumerate(FEATURES):
        p = config["profiles"][name]
        observed = proportions(batch[:, i], p["cutpoints"])
        score = psi(np.array(p["reference"]), observed)
        records.append({
            "feature": name,
            "psi": round(score, 6),
            "alert": bool(score > threshold),
            "reference_shares": [round(v, 4) for v in p["reference"]],
            "batch_shares": [round(v, 4) for v in observed],
        })
    return {
        "alert": any(row["alert"] for row in records),
        "window_size": window_size,
        "psi_threshold": threshold,
        "features": records,
    }
