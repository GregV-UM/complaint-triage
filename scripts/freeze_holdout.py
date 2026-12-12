import hashlib

from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.data import check_narratives, load_narratives, split_masks

OUT = PROJECT_ROOT / "holdout" / "holdout_manifest.csv"


def main():
    cfg = load_config()
    df = load_narratives(cfg)
    check_narratives(df, cfg)
    _, _, te = split_masks(df, cfg)
    #ids, dates and true labels only: no narrative text in the repository
    h = df.loc[te, ["complaint_id", "date", "product"]].sort_values("complaint_id")
    h["date"] = h["date"].dt.strftime("%Y-%m-%d")
    h.to_csv(OUT, index=False, lineterminator="\n")
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"rows {len(h):,}, dates {h.date.min()} to {h.date.max()}, labels {h['product'].nunique()}")
    print(f"complaint_id dtype {df.complaint_id.dtype}, unique ids {h.complaint_id.is_unique}")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
