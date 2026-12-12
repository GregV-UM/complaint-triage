"""train the given model and record every candidate as an mlflow run

  complaint-track --split forward   trained before the change, three candidates scored on the frozen holdout
  complaint-track --split random    the retrained recipe on a random split of the whole period, for comparison
"""
import argparse
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from complaint_triage import crosswalk as cw
from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.data import add_columns, check_narratives, load_narratives, split_masks
from complaint_triage.evaluate import baselines, interval, score, sha256
from complaint_triage.features import build_vectorizer, feature_text
from complaint_triage.logging_setup import setup_logging

log = logging.getLogger(__name__)

#name, training labels, translate answers through the crosswalk
CANDIDATES = [
    ("given_untouched", "product", False),
    ("given_crosswalked_predictions", "product", True),
    ("retrained_crosswalked_labels", "product_new", False),
]


class Router(mlflow.pyfunc.PythonModel):
    """tf-idf and linear svm; optionally translates old-taxonomy answers through the crosswalk"""

    def __init__(self, pipeline, crosswalk_predictions=False):
        self.pipeline = pipeline
        self.crosswalk_predictions = crosswalk_predictions

    def predict(self, context, model_input, params=None):
        text = model_input["text"] if isinstance(model_input, pd.DataFrame) else model_input
        pred = self.pipeline.predict(text)
        if self.crosswalk_predictions:
            pred = np.array([cw.crosswalk_prediction(p) for p in pred])
        return pred


def git_state():
    """the commit, and whether tracked files differ from it: a dirty run cannot be rebuilt from its commit"""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit, str(bool(dirty)).lower()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def common_tags(cfg) -> dict:
    commit, dirty = git_state()
    raw = cfg["data_dir"] / "raw" / "rows.csv"
    return {"git_commit": commit, "git_dirty": dirty,
            "data_sha256": sha256(raw) if raw.exists() else "unknown",
            "holdout_sha256": sha256(PROJECT_ROOT / cfg["holdout_path"]),
            "crosswalk_version": cw.CROSSWALK_VERSION}


def common_params(cfg) -> dict:
    return {"seed": cfg["seed"], "max_features": cfg["max_features"], "C": 0.5,
            "train_start": str(cfg["train_start"].date()), "train_end": str(cfg["train_end"].date()),
            "holdout_start": cfg["holdout_start"], "holdout_end": str(cfg["test_end"].date())}


def log_scores(prefix, y, p, seed) -> dict:
    m = score(y, p)
    for name in list(m):
        m[f"{name}_low"], m[f"{name}_high"] = interval(y, p, name, seed)
    m["dead_label_share"] = float(np.mean(~np.isin(p, list(cw.NEW_LABELS))))
    m.update({f"baseline_{k}": v for k, v in baselines(y).items()})
    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in m.items()})
    return m


def log_router(pipeline, crosswalk_predictions):
    info = mlflow.pyfunc.log_model(name="model", python_model=Router(pipeline, crosswalk_predictions),
                                   pip_requirements=[f"scikit-learn=={sklearn.__version__}", "numpy", "pandas"],
                                   code_paths=[str(PROJECT_ROOT / "src" / "complaint_triage")])
    mlflow.set_tag("model_uri", info.model_uri)


def fit_vectorizer(cfg, text):
    t0 = time.time()
    vec = build_vectorizer(cfg["max_features"])
    X = vec.fit_transform(text)
    vec.__dict__.pop("stop_words_", None)
    return vec, X, time.time() - t0


def forward(cfg, df):
    tr, va, te = split_masks(df, cfg)
    text = feature_text(df)
    vec, X_tr, t_tfidf = fit_vectorizer(cfg, text[tr])
    X_va, X_te = vec.transform(text[va]), vec.transform(text[te])
    y_te = df.loc[te, "product"].to_numpy(str)
    ids = df.loc[te, "complaint_id"].to_numpy()
    tags = common_tags(cfg)
    params = {**common_params(cfg), "train_rows": int(tr.sum()), "holdout_rows": int(te.sum())}
    fitted = {}
    for name, label, cross in CANDIDATES:
        with mlflow.start_run(run_name=name) as run:
            t0 = time.time()
            if label not in fitted:
                fitted[label] = LinearSVC(C=0.5).fit(X_tr, df.loc[tr, label])
            clf = fitted[label]
            pred = clf.predict(X_te)
            if cross:
                pred = np.array([cw.crosswalk_prediction(p) for p in pred])
            pred = pred.astype(str)
            labels = "old taxonomy" if label == "product" else f"crosswalk {cw.CROSSWALK_VERSION}"
            mlflow.log_params({**params, "candidate": name, "train_labels": labels,
                               "crosswalk_predictions": str(cross).lower()})
            mlflow.set_tags({**tags, "split": "forward", "candidate": name})
            m = log_scores("holdout", y_te, pred, cfg["seed"])
            if label == "product":
                valid = score(df.loc[va, "product"].to_numpy(str), clf.predict(X_va).astype(str))
                mlflow.log_metrics({f"valid_{k}": v for k, v in valid.items()})
            mlflow.log_metrics({"seconds_tfidf": t_tfidf, "seconds_fit": time.time() - t0})
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "holdout_predictions.csv"
                preds = pd.DataFrame({"complaint_id": ids, "predicted": pred}).sort_values("complaint_id")
                preds.to_csv(out, index=False, lineterminator="\n")
                mlflow.log_artifact(str(out))
            log_router(Pipeline([("tfidf", vec), ("svm", clf)]), cross)
            log.info("%s: run %s, holdout accuracy %.4f, macro-F1 %.4f (%.4f to %.4f)", name, run.info.run_id,
                     m["accuracy"], m["macro_f1"], m["macro_f1_low"], m["macro_f1_high"])


def random_split(cfg, df):
    period = ((df.date >= cfg["train_start"]) & (df.date < cfg["test_end"])).to_numpy()
    tr_forward, _, _ = split_masks(df, cfg)
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(np.flatnonzero(period))
    n_test = len(idx) // 5
    #same training size as the forward split, so only the choice of rows differs
    test_idx, train_idx = idx[:n_test], idx[n_test:][: int(tr_forward.sum())]
    text, y = feature_text(df), df["product_new"].to_numpy(str)
    with mlflow.start_run(run_name="retrained_random_split") as run:
        vec, X_tr, t_tfidf = fit_vectorizer(cfg, text.iloc[train_idx])
        t0 = time.time()
        clf = LinearSVC(C=0.5).fit(X_tr, y[train_idx])
        pred = clf.predict(vec.transform(text.iloc[test_idx])).astype(str)
        mlflow.log_params({**common_params(cfg), "candidate": "retrained_random_split",
                           "train_labels": f"crosswalk {cw.CROSSWALK_VERSION}", "crosswalk_predictions": "false",
                           "train_rows": len(train_idx), "random_test_rows": len(test_idx)})
        mlflow.set_tags({**common_tags(cfg), "split": "random", "candidate": "retrained_random_split"})
        m = log_scores("random", y[test_idx], pred, cfg["seed"])
        after = float(np.mean(df["date"].to_numpy()[test_idx] >= cfg["taxonomy_change"].to_datetime64()))
        mlflow.log_metrics({"random_test_after_change_share": after, "seconds_tfidf": t_tfidf,
                            "seconds_fit": time.time() - t0})
        log.info("random split: run %s, accuracy %.4f, macro-F1 %.4f (%.4f to %.4f), %.1f%% of test after the change",
                 run.info.run_id, m["accuracy"], m["macro_f1"], m["macro_f1_low"], m["macro_f1_high"], 100 * after)


def main(argv=None):
    parser = argparse.ArgumentParser(description="train the given model and track every candidate in mlflow")
    parser.add_argument("--split", choices=["forward", "random"], default="forward")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        cfg = load_config()
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        np.random.seed(cfg["seed"])
        df = load_narratives(cfg)
        check_narratives(df, cfg)
        df = add_columns(df, cfg)
        if args.split == "forward":
            forward(cfg, df)
        else:
            random_split(cfg, df)
    except Exception:
        log.exception("tracking failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
