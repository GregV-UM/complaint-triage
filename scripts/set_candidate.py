import json
import os
import shutil
import sys

import mlflow.artifacts

from complaint_triage.config import load_config
from complaint_triage.evaluate import CANDIDATE, CANDIDATE_INFO


def main():
    name = sys.argv[1]
    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], max_results=1, order_by=["start_time DESC"],
                              filter_string=f"tags.split = 'forward' and tags.candidate = '{name}'")
    if runs.empty:
        sys.exit(f"no forward run for {name}")
    run_id = runs.iloc[0]["run_id"]
    shutil.copyfile(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="holdout_predictions.csv"), CANDIDATE)
    CANDIDATE_INFO.write_text(json.dumps({"candidate": name, "run_id": run_id}, indent=2) + "\n")
    print(f"candidate set to {name}, run {run_id}")


if __name__ == "__main__":
    main()
