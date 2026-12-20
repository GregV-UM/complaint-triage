import os

import mlflow.artifacts
import pandas as pd
from sklearn.metrics import f1_score

from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.evaluate import baselines, score

OUT = PROJECT_ROOT / "models" / "predictions"


def main():
    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], filter_string="tags.split = 'forward'",
                              order_by=["start_time DESC"]).drop_duplicates("tags.candidate")
    holdout = pd.read_csv(PROJECT_ROOT / cfg["holdout_path"])
    y = holdout["product"].to_numpy(str)
    labels = sorted(set(y))
    base = baselines(y)
    print(f"baseline, always '{holdout['product'].mode()[0]}': accuracy {base['accuracy']:.4f}, macro-F1 {base['macro_f1']:.4f}")
    table = {"support": holdout["product"].value_counts().reindex(labels)}
    for _, r in runs.iterrows():
        name = r["tags.candidate"]
        (OUT / name).mkdir(parents=True, exist_ok=True)
        path = mlflow.artifacts.download_artifacts(run_id=r["run_id"], artifact_path="holdout_predictions.csv",
                                                   dst_path=str(OUT / name))
        p = holdout.merge(pd.read_csv(path), on="complaint_id", how="left")["predicted"].to_numpy(str)
        m = score(y, p)
        print(f"{name}: run {r['run_id']}, accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}")
        table[name] = f1_score(y, p, labels=labels, average=None)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(table, index=labels).round(3).to_string())


if __name__ == "__main__":
    main()
