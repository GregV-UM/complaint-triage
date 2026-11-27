import importlib

from fastapi.testclient import TestClient

from complaint_triage.crosswalk import NEW_LABELS
from complaint_triage.model import save_router
from complaint_triage.train import run


def test_api_routes_and_reports_metrics(tiny, cfg, monkeypatch):
    cfg["max_features"] = 1000
    result = run(cfg, tiny)
    path = cfg["model_dir"] / "router.joblib"
    save_router(path, result["vectorizer"], result["model"], {"model_version": "test", "crosswalk_version": "1.0.0"})
    monkeypatch.setenv("MODEL_PATH", str(path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    import complaint_triage.api as api
    importlib.reload(api)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        body = client.post("/predict", json={"complaint_id": "1", "text": "my mortgage escrow servicer"}).json()
        assert body["label"] in NEW_LABELS and body["model_version"] == "test"
        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert "prediction_latency_seconds" in client.get("/metrics").text
