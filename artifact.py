"""Data-only artifact I/O. Neither serving nor monitoring deserializes executable code."""

import hashlib
import json
from pathlib import Path

import numpy as np

from data import FEATURES, WINDOW

SCHEMA_VERSION = 1


def _digest(body: dict) -> str:
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_artifact(path: Path, body: dict) -> str:
    digest = _digest(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps({**body, "artifact_sha256": digest}, sort_keys=True, indent=2) + "\n")
    temp.replace(path)
    return digest


def load_artifact(path: Path) -> dict:
    artifact = json.loads(path.read_text())
    code = artifact.pop("artifact_sha256", "")
    if code != _digest(artifact):
        raise ValueError("artifact digest mismatch")
    if (
        artifact.get("schema_version") != SCHEMA_VERSION
        or artifact.get("features") != list(FEATURES)
        or artifact["monitor"].get("window_size") != WINDOW
    ):
        raise ValueError("incompatible model artifact; retrain using this checkout")
    return {**artifact, "artifact_sha256": code}


def scores(x: np.ndarray, model: dict) -> np.ndarray:
    z = ((x - model["mean"]) / model["scale"]) @ model["coef"] + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))
