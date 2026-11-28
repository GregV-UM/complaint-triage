"""Send real test-period narratives to the API at a steady rate and report latency.

With --check, also route the same narratives offline with models/router.joblib and report
how often the API and the offline model agree (training-serving skew check).
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from complaint_triage.config import load_config


def send(url, cid, text):
    body = json.dumps({"complaint_id": str(cid), "text": text}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            label = json.load(resp)["label"]
        return time.perf_counter() - start, label
    except Exception:
        return time.perf_counter() - start, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8888/predict")
    ap.add_argument("--rate", type=float, default=5, help="requests per second")
    ap.add_argument("--duration", type=int, default=120, help="seconds")
    ap.add_argument("--check", action="store_true", help="compare API answers with the offline model")
    args = ap.parse_args()

    cfg = load_config()
    df = pd.read_parquet(cfg["data_dir"] / "processed" / "cfpb_narratives.parquet", columns=["complaint_id", "date", "text"])
    test = df[(df.date >= cfg["taxonomy_change"]) & (df.date < cfg["test_end"])]
    n = int(args.rate * args.duration)
    sample = test.sample(n=n, random_state=cfg["seed"], replace=n > len(test))
    #free the full table so the client does not compete with the service for memory
    del df, test

    results = [None] * n
    with ThreadPoolExecutor(max_workers=32) as pool:
        t0 = time.perf_counter()
        for i, (cid, text) in enumerate(zip(sample.complaint_id, sample.text)):
            #keep a steady arrival rate regardless of how long each answer takes
            wait = t0 + i / args.rate - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            pool.submit(lambda i=i, cid=cid, text=text: results.__setitem__(i, send(args.url, cid, text)))
        pool.shutdown(wait=True)
        elapsed = time.perf_counter() - t0

    lat = np.array([r[0] for r in results if r[1] is not None]) * 1000
    errors = sum(r[1] is None for r in results)
    print(f"sent {n} requests in {elapsed:.0f}s ({n / elapsed:.1f}/s), errors {errors}")
    if len(lat):
        print(f"latency ms: p50 {np.percentile(lat, 50):.1f}, p95 {np.percentile(lat, 95):.1f}, "
              f"p99 {np.percentile(lat, 99):.1f}, max {lat.max():.1f}")

    if args.check:
        from complaint_triage.model import load_router, route
        offline = [r["label"] for r in route(load_router(cfg["model_dir"] / "router.joblib"), sample.text)]
        api = [r[1] for r in results]
        agree = sum(a == b for a, b in zip(api, offline) if a is not None)
        print(f"API vs offline model: {agree}/{n - errors} identical labels")


if __name__ == "__main__":
    main()
