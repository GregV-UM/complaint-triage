import os

import matplotlib
import mlflow
import numpy as np
import pandas as pd

from complaint_triage import crosswalk as cw
from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.data import add_columns, split_masks
from complaint_triage.evaluate import score
from complaint_triage.track import git_state

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SOURCE_RUN = "ed6091436b524e6b9f8745f3dee13391"
PREDICTIONS = PROJECT_ROOT / "models" / "predictions" / "retrained_crosswalked_labels" / "holdout_predictions.csv"
OUT_CSV, OUT_PNG = PROJECT_ROOT / "docs" / "drift_monthly.csv", PROJECT_ROOT / "docs" / "drift.png"
LABELS = sorted(cw.NEW_LABELS)


def mix(values):
    return pd.Series(values).value_counts(normalize=True).reindex(LABELS, fill_value=0).to_numpy()


def psi(expected, actual, eps=1e-4):
    e, a = np.clip(expected, eps, None), np.clip(actual, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    cfg = load_config()
    #reference: the category mix the model was trained on, in the new taxonomy
    cols = pd.read_parquet(cfg["data_dir"] / "processed" / "cfpb_narratives.parquet",
                           columns=["date", "product", "sub_product"])
    cols = add_columns(cols, cfg)
    tr, _, _ = split_masks(cols, cfg)
    reference = mix(cols.loc[tr, "product_new"])

    holdout = pd.read_csv(PROJECT_ROOT / cfg["holdout_path"], parse_dates=["date"])
    df = holdout.merge(pd.read_csv(PREDICTIONS), on="complaint_id", how="left")
    rows = []
    for month, g in df.groupby(df["date"].dt.to_period("M")):
        m = score(g["product"].to_numpy(str), g["predicted"].to_numpy(str))
        rows.append({"month": str(month), "complaints": len(g),
                     "psi_true_mix": psi(reference, mix(g["product"])),
                     "psi_predicted_mix": psi(reference, mix(g["predicted"])),
                     "macro_f1": m["macro_f1"], "worst_f1": m["worst_f1"], "accuracy": m["accuracy"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT_CSV, index=False, float_format="%.4f")

    x = pd.PeriodIndex(table["month"], freq="M").to_timestamp()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, dpi=200)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.tick_params(colors="#666666", labelsize=9)
    top.plot(x, table["psi_predicted_mix"], color="#257de0", linewidth=2, marker="o", markersize=4, label="PSI, predicted category mix")
    top.plot(x, table["psi_true_mix"], color="#f47230", linewidth=2, marker="o", markersize=4, label="PSI, true category mix")
    top.axhline(0.25, color="#666666", linewidth=1, linestyle="--")
    top.text(x[0], 0.255, "alert 0.25", color="#666666", fontsize=8, va="bottom")
    top.set_ylabel("PSI vs training mix", color="#191919", fontsize=10)
    top.legend(frameon=False, fontsize=9, loc="upper right")
    bottom.plot(x, table["macro_f1"], color="#00b894", linewidth=2, marker="o", markersize=4, label="Macro-F1")
    bottom.plot(x, table["worst_f1"], color="#6a4ce2", linewidth=2, marker="o", markersize=4, label="Worst category F1")
    bottom.axhline(cfg["gate_threshold"], color="#666666", linewidth=1, linestyle="--")
    bottom.text(x[0], cfg["gate_threshold"] + 0.005, f"gate {cfg['gate_threshold']:.2f}", color="#666666", fontsize=8, va="bottom")
    bottom.set_ylabel("Score on that month", color="#191919", fontsize=10)
    bottom.set_ylim(0, 1)
    bottom.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("complaint_router version 2: drift and quality by month on the frozen holdout", fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(OUT_PNG)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    commit, dirty = git_state()
    with mlflow.start_run(run_name="monitoring_drift") as run:
        mlflow.set_tags({"split": "monitoring", "source_run": SOURCE_RUN, "git_commit": commit, "git_dirty": dirty})
        mlflow.log_artifact(str(OUT_CSV))
        mlflow.log_artifact(str(OUT_PNG))
        print(f"mlflow run {run.info.run_id}")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
