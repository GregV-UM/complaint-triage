from complaint_triage.crosswalk import NEW_LABELS
from complaint_triage.model import load_router, route, save_router
from complaint_triage.train import run


def test_training_is_deterministic(tiny, cfg):
    cfg["max_features"] = 1000
    a, b = run(cfg, tiny), run(cfg, tiny)
    assert a["valid"] == b["valid"] and a["test"] == b["test"]


def test_saved_router_predicts_only_new_labels(tiny, cfg):
    cfg["max_features"] = 1000
    result = run(cfg, tiny)
    path = cfg["model_dir"] / "router.joblib"
    save_router(path, result["vectorizer"], result["model"], {"model_version": "test"})
    out = route(load_router(path), ["my mortgage escrow servicer", "a collector keeps calling"])
    assert all(o["label"] in NEW_LABELS for o in out)
    assert len(out[0]["top"]) == 3
