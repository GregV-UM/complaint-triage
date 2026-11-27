import json
import logging
import subprocess
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from complaint_triage import crosswalk as cw
from complaint_triage.config import load_config
from complaint_triage.data import add_columns, check_narratives, load_narratives, split_masks
from complaint_triage.features import build_vectorizer, feature_text
from complaint_triage.logging_setup import setup_logging
from complaint_triage.model import save_router

log = logging.getLogger(__name__)


def scores(y, p) -> dict:
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "dead_label_share": round(float(np.mean(~np.isin(p, list(cw.NEW_LABELS)))), 4)}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(cfg: dict, df) -> dict:
    np.random.seed(cfg["seed"])
    check_narratives(df, cfg)
    df = add_columns(df, cfg)
    tr, va, te = split_masks(df, cfg)
    log.info("train %d, valid %d (old taxonomy), test %d (new taxonomy)", tr.sum(), va.sum(), te.sum())
    text = feature_text(df)

    t0 = time.time()
    vec = build_vectorizer(cfg["max_features"])
    X_tr = vec.fit_transform(text[tr])
    X_va, X_te = vec.transform(text[va]), vec.transform(text[te])
    t_tfidf = time.time() - t0
    log.info("TF-IDF: %d features in %.0fs", X_tr.shape[1], t_tfidf)

    t0 = time.time()
    clf_old = LinearSVC(C=0.5).fit(X_tr, df.loc[tr, "product"])
    p_va = clf_old.predict(X_va)
    t_fit = time.time() - t0
    valid = {"accuracy": round(float(accuracy_score(df.loc[va, "product"], p_va)), 4),
             "macro_f1": round(float(f1_score(df.loc[va, "product"], p_va, average="macro")), 4)}
    log.info("validation (old labels): accuracy %.3f, macro-F1 %.3f, fit %.0fs", valid["accuracy"], valid["macro_f1"], t_fit)

    y_te = df.loc[te, "product"].values
    p_raw = clf_old.predict(X_te)
    p_mapped = np.array([cw.crosswalk_prediction(p) for p in p_raw])
    t0 = time.time()
    clf_new = LinearSVC(C=0.5).fit(X_tr, df.loc[tr, "product_new"])
    p_retrained = clf_new.predict(X_te)
    t_retrain = time.time() - t0
    test = {"untouched": scores(y_te, p_raw), "crosswalked_predictions": scores(y_te, p_mapped),
            "retrained": scores(y_te, p_retrained)}
    for name, s in test.items():
        log.info("test %s: accuracy %.3f, macro-F1 %.3f, dead labels %.1f%%", name, s["accuracy"], s["macro_f1"], 100 * s["dead_label_share"])

    return {"rows": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
            "n_features": int(X_tr.shape[1]), "valid": valid, "test": test,
            "seconds": {"tfidf": round(t_tfidf), "fit": round(t_fit), "retrain": round(t_retrain)},
            "vectorizer": vec, "model": clf_new}


def main() -> None:
    setup_logging()
    try:
        cfg = load_config()
        t_start = time.time()
        result = run(cfg, load_narratives(cfg))
        meta = {"model_version": "0.1.0", "crosswalk_version": cw.CROSSWALK_VERSION,
                "taxonomy_version": cw.NEW_TAXONOMY_VERSION, "seed": cfg["seed"],
                "max_features": cfg["max_features"], "git_commit": git_commit(), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        save_router(cfg["model_dir"] / "router.joblib", result.pop("vectorizer"), result.pop("model"), meta)
        result["seconds"]["total"] = round(time.time() - t_start)
        result["meta"] = meta
        (cfg["model_dir"] / "metrics.json").write_text(json.dumps(result, indent=2))
        log.info("finished in %ds, metrics in %s", result["seconds"]["total"], cfg["model_dir"] / "metrics.json")
    except Exception:
        log.exception("training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
