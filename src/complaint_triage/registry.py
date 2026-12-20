"""work with the complaint router in the mlflow model registry

  complaint-registry register NAME          register a candidate's latest forward run, only if it passed the gate
  complaint-registry alias champion 2       point an alias at a version
  complaint-registry card 2 docs/model_card.md
  complaint-registry show                   list versions and aliases
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from complaint_triage.config import load_config
from complaint_triage.logging_setup import setup_logging

log = logging.getLogger(__name__)


def find_run(client, cfg, candidate):
    exp = client.get_experiment_by_name(cfg["mlflow"]["experiment"])
    runs = client.search_runs([exp.experiment_id], max_results=1, order_by=["attributes.start_time DESC"],
                              filter_string=f"tags.split = 'forward' and tags.candidate = '{candidate}'")
    return runs[0] if runs else None


def register(client, cfg, candidate) -> int:
    run = find_run(client, cfg, candidate)
    if run is None:
        log.error("no forward run found for %s", candidate)
        return 1
    name, threshold = cfg["gate_metric"], cfg["gate_threshold"]
    value = run.data.metrics.get(f"holdout_{name}", float("nan"))
    if not value >= threshold:
        log.error("run %s failed the gate (%s %.3f, threshold %.2f): tracked, but not registered",
                  run.info.run_id, name, value, threshold)
        return 1
    if run.data.tags.get("git_dirty") != "false":
        log.error("run %s came from uncommitted changes: commit, train again, then register", run.info.run_id)
        return 1
    version = mlflow.register_model(run.data.tags["model_uri"], cfg["mlflow"]["model_name"],
                                    tags={"candidate": candidate, "run_id": run.info.run_id})
    log.info("registered run %s (%s) as version %s", run.info.run_id, candidate, version.version)
    return 0


def show(client, cfg) -> int:
    name = cfg["mlflow"]["model_name"]
    if not client.search_registered_models(filter_string=f"name='{name}'"):
        log.error("no model called %s is registered yet", name)
        return 1
    aliases = {}
    for alias, version in client.get_registered_model(name).aliases.items():
        aliases.setdefault(version, []).append(alias)
    for v in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
        m = client.get_run(v.tags["run_id"]).data.metrics
        print(f"version {v.version}  {v.tags.get('candidate', ''):<30} macro_f1 {m.get('holdout_macro_f1', float('nan')):.3f}  "
              f"worst_f1 {m.get('holdout_worst_f1', float('nan')):.3f}  {' '.join(aliases.get(v.version, []))}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="work with the complaint router registry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("register").add_argument("candidate")
    alias = sub.add_parser("alias")
    alias.add_argument("alias")
    alias.add_argument("version")
    card = sub.add_parser("card")
    card.add_argument("version")
    card.add_argument("path")
    sub.add_parser("show")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    client = MlflowClient()
    name = cfg["mlflow"]["model_name"]
    if args.command == "register":
        sys.exit(register(client, cfg, args.candidate))
    if args.command == "alias":
        client.set_registered_model_alias(name, args.alias, args.version)
        log.info("%s@%s -> version %s", name, args.alias, args.version)
    elif args.command == "card":
        client.update_model_version(name, args.version, description=Path(args.path).read_text())
        log.info("model card %s attached to %s version %s", args.path, name, args.version)
    elif args.command == "show":
        sys.exit(show(client, cfg))
    sys.exit(0)


if __name__ == "__main__":
    main()
