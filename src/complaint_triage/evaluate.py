"""quality gate: score a candidate's predictions on the frozen holdout

exit codes: 0 pass, 1 below the threshold, 2 the holdout changed, 3 a file is missing or does not match
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.logging_setup import setup_logging

log = logging.getLogger(__name__)

CANDIDATE = PROJECT_ROOT / "holdout" / "candidate_predictions.csv"
CANDIDATE_INFO = PROJECT_ROOT / "holdout" / "candidate.json"


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _codes(y, p):
    y, p = np.asarray(y, dtype=str), np.asarray(p, dtype=str)
    labels = np.array(sorted(set(y) | set(p)))
    return np.searchsorted(labels, y), np.searchsorted(labels, p), len(labels)


def _macro_f1(yc, pc, k) -> float:
    #same as sklearn's macro f1 over the labels in the truth or the predictions, but fast enough to bootstrap
    cm = np.bincount(yc * k + pc, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    total = cm.sum(axis=1) + cm.sum(axis=0)
    present = total > 0
    f1 = np.divide(2 * tp, total, out=np.zeros(k), where=present)
    return float(f1[present].mean())


def _worst_class_f1(yc, pc, k) -> float:
    #lowest f1 of any category in the truth: shows a team that gets almost none of its complaints
    cm = np.bincount(yc * k + pc, minlength=k * k).reshape(k, k)
    total = cm.sum(axis=1) + cm.sum(axis=0)
    f1 = np.divide(2 * np.diag(cm).astype(float), total, out=np.zeros(k), where=total > 0)
    return float(f1[cm.sum(axis=1) > 0].min())


METRICS = {
    "accuracy": lambda yc, pc, k: float(np.mean(yc == pc)),
    "macro_f1": _macro_f1,
    "worst_f1": _worst_class_f1,
}


def score(y, p) -> dict:
    yc, pc, k = _codes(y, p)
    return {name: metric(yc, pc, k) for name, metric in METRICS.items()}


def interval(y, p, name, seed, rounds=1000) -> list:
    """95 % bootstrap interval: how far the metric could move on another sample this size"""
    yc, pc, k = _codes(y, p)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        rows = rng.integers(0, len(yc), len(yc))
        values.append(METRICS[name](yc[rows], pc[rows], k))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def baselines(y) -> dict:
    """what a model with no skill scores: always the most common label"""
    y = np.asarray(y, dtype=str)
    labels, counts = np.unique(y, return_counts=True)
    return score(y, np.full(len(y), labels[counts.argmax()]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="apply the quality gate to a candidate's holdout predictions")
    parser.add_argument("--predictions", default=str(CANDIDATE))
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config()
    holdout_path, pred_path = PROJECT_ROOT / cfg["holdout_path"], Path(args.predictions)

    #0. a missing file is neither a weak model nor a moved goalpost
    for path in (holdout_path, pred_path):
        if not path.exists():
            log.error("cannot run the gate: %s not found", path)
            sys.exit(3)

    #1. the goalposts: refuse to run if the frozen holdout has changed
    actual = sha256(holdout_path)
    if actual != cfg["holdout_sha256"]:
        log.error("holdout fingerprint changed: expected %s, found %s", cfg["holdout_sha256"][:12], actual[:12])
        sys.exit(2)

    #2. the candidate must answer every holdout complaint, once
    holdout, pred = pd.read_csv(holdout_path), pd.read_csv(pred_path)
    merged = holdout.merge(pred, on="complaint_id", how="left")
    missing = int(merged["predicted"].isna().sum())
    if missing or len(pred) != len(holdout):
        log.error("predictions do not match the holdout: %d missing, %d predictions for %d complaints",
                  missing, len(pred), len(holdout))
        sys.exit(3)

    #3. score, with a no-skill baseline and an interval
    y, p = merged["product"].to_numpy(str), merged["predicted"].to_numpy(str)
    metrics, base = score(y, p), baselines(y)
    name, threshold = cfg["gate_metric"], cfg["gate_threshold"]
    low, high = interval(y, p, name, cfg["seed"])
    info = {}
    if pred_path.resolve() == CANDIDATE.resolve() and CANDIDATE_INFO.exists():
        info = json.loads(CANDIDATE_INFO.read_text())
    print(f"candidate {info.get('candidate', pred_path.name)}, mlflow run {info.get('run_id', 'unknown')}")
    print(f"scored on the frozen holdout from {cfg['holdout_start']} ({len(y):,} complaints)")
    for metric, value in metrics.items():
        print(f"  {metric:<9} {value:.3f}   baseline {base[metric]:.3f}")
    print(f"  interval  {low:.3f} to {high:.3f}   95 % bootstrap interval for {name}")

    #4. the gate
    value = metrics[name]
    if value < threshold:
        print(f"GATE FAIL: {name} {value:.3f} is below {threshold:.3f}")
        sys.exit(1)
    print(f"GATE PASS: {name} {value:.3f} meets {threshold:.3f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
