import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from complaint_triage.db import save_prediction
from complaint_triage.logging_setup import setup_logging
from complaint_triage.metrics import INPUTS, LATENCY, PREDICTIONS
from complaint_triage.model import load_router, route

setup_logging()
log = logging.getLogger(__name__)

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/router.joblib"))
ROUTER = {}


@asynccontextmanager
async def lifespan(app):
    ROUTER.update(load_router(MODEL_PATH))
    meta = ROUTER["meta"]
    ROUTER["version"] = os.environ.get("MODEL_VERSION", meta["model_version"])
    log.info("loaded router %s (commit %s, crosswalk %s)", ROUTER["version"], meta.get("git_commit"), meta.get("crosswalk_version"))
    yield


app = FastAPI(title="Complaint triage", lifespan=lifespan)


class Complaint(BaseModel):
    complaint_id: str | None = None
    text: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": ROUTER["version"]}


@app.post("/predict")
def predict(item: Complaint):
    start = time.perf_counter()
    meta = ROUTER["meta"]
    #the metric times the whole request (model and database write); the stored row keeps the model time only
    with LATENCY.time():
        result = route(ROUTER, [item.text])[0]
        latency_ms = (time.perf_counter() - start) * 1000
        save_prediction(item.complaint_id, len(item.text), result["label"], result["top"][0]["score"], result["top"],
                        ROUTER["version"], meta.get("crosswalk_version"), latency_ms)
    PREDICTIONS.inc()
    INPUTS.observe(len(item.text))
    log.info("routed complaint %s to %s (model %s)", item.complaint_id, result["label"], ROUTER["version"])
    return {"complaint_id": item.complaint_id, "label": result["label"], "top": result["top"],
            "model_version": ROUTER["version"], "crosswalk_version": meta.get("crosswalk_version"),
            "taxonomy_version": meta.get("taxonomy_version")}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
