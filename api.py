"""Serve the local demo and typed JSON endpoints from one versioned artifact."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from artifact import load_artifact, scores
from data import BOUNDS, FEATURES, WINDOW, demo_batch
from monitor import monitor

STATIC = Path(__file__).resolve().parent


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")
    amount_units: Annotated[float, Field(strict=True, ge=BOUNDS[0][0], le=BOUNDS[0][1], allow_inf_nan=False)]
    account_age_days: Annotated[int, Field(strict=True, ge=BOUNDS[1][0], le=BOUNDS[1][1])]
    events_last_day: Annotated[int, Field(strict=True, ge=BOUNDS[2][0], le=BOUNDS[2][1])]
    quality_index: Annotated[float, Field(strict=True, ge=BOUNDS[3][0], le=BOUNDS[3][1], allow_inf_nan=False)]

    def vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURES]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: Annotated[list[Event], Field(min_length=WINDOW, max_length=WINDOW)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("DRIFT_ARTIFACT", "build/model.json"))
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Generate it with python train.py")
    app.state.artifact = load_artifact(path)
    yield


app = FastAPI(title="Drift-Aware ML | Synthetic Reconciliation", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(_request: Request, exc: RequestValidationError):
    # Return error locations without echoing supplied values (including NaN).
    errors = [{"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
              for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "live-dashboard.html")


@app.get("/assets/demo.css", include_in_schema=False)
def css():
    return FileResponse(STATIC / "demo.css", media_type="text/css")


@app.get("/assets/demo.js", include_in_schema=False)
def javascript():
    return FileResponse(STATIC / "demo.js", media_type="application/javascript")


@app.get("/health")
def health(request: Request):
    artifact = request.app.state.artifact
    return {k: artifact[k] for k in ("schema_version", "model_version", "artifact_sha256")}


@app.get("/model-card")
def model_card(request: Request):
    a = request.app.state.artifact
    return {k: a[k] for k in ("model_version", "artifact_sha256", "features", "sources", "report")}


@app.post("/predict")
def predict(event: Event, request: Request):
    a = request.app.state.artifact
    model = a["model"]
    score = float(scores(np.array([event.vector()]), model)[0])
    return {
        "review_score": score, "flag_for_review": score >= model["threshold"],
        "threshold": model["threshold"], "model_version": a["model_version"],
        "artifact_sha256": a["artifact_sha256"],
    }


def _monitor(rows: np.ndarray, request: Request) -> dict:
    a = request.app.state.artifact
    return {**monitor(rows, a["monitor"]), "artifact_sha256": a["artifact_sha256"]}


@app.post("/monitor")
def monitor_rows(batch: Batch, request: Request):
    return _monitor(np.array([row.vector() for row in batch.rows]), request)


@app.get("/demo/batches/{scenario}")
def monitor_scenario(scenario: Literal["stable", "shifted"], request: Request):
    return {**_monitor(demo_batch(scenario), request), "scenario": scenario}
