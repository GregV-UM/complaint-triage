import logging
from pathlib import Path

import joblib
import numpy as np

log = logging.getLogger(__name__)


def save_router(path: Path, vectorizer, model, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    #stop_words_ holds every pruned n-gram; prediction never uses it and it makes the file huge
    if hasattr(vectorizer, "stop_words_"):
        del vectorizer.stop_words_
    joblib.dump({"vectorizer": vectorizer, "model": model, "meta": meta}, path)
    log.info("saved router to %s (%.1f MB)", path, path.stat().st_size / 1e6)


def load_router(path: Path) -> dict:
    return joblib.load(path)


def route(router: dict, texts, top_k: int = 3) -> list[dict]:
    """Shared by training checks and the API, so both apply the same preprocessing."""
    X = router["vectorizer"].transform(list(texts))
    scores = router["model"].decision_function(X)
    classes = router["model"].classes_
    out = []
    for row in np.atleast_2d(scores):
        order = np.argsort(-row)[:top_k]
        out.append({"label": classes[order[0]],
                    "top": [{"label": classes[i], "score": float(row[i])} for i in order]})
    return out
