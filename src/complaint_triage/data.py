import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pc

from complaint_triage.crosswalk import NEW_LABELS, OLD_LABELS, crosswalk

log = logging.getLogger(__name__)

COLUMNS = {
    "Date received": "date", "Product": "product", "Sub-product": "sub_product", "Issue": "issue",
    "Sub-issue": "sub_issue", "Consumer complaint narrative": "text", "Company": "company",
    "State": "state", "Submitted via": "channel", "Company response to consumer": "response",
    "Timely response?": "timely", "Consumer disputed?": "disputed", "Complaint ID": "complaint_id",
    "Tags": "tags",
}
KEEP = ["complaint_id", "date", "product", "sub_product", "issue", "sub_issue", "text", "company",
        "state", "channel", "response", "timely", "disputed", "tags"]


def get_raw(filename: str, cfg: dict) -> Path:
    local = cfg["data_dir"] / "raw" / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(cfg["kaggle_handle"], path=filename))


def load_narratives(cfg: dict) -> pd.DataFrame:
    """Complaints that carry a narrative, with tidy column names; cached as parquet."""
    raw, processed = cfg["data_dir"] / "raw", cfg["data_dir"] / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    cache = processed / "cfpb_narratives.parquet"
    if cache.exists():
        log.info("loading cached narratives from %s", cache)
        return pd.read_parquet(cache)
    t = time.time()
    src = get_raw("rows.csv", cfg) if (raw / "rows.csv").exists() or not (raw / "cfpb_rows.csv").exists() else raw / "cfpb_rows.csv"
    tbl = pc.read_csv(src, read_options=pc.ReadOptions(block_size=1 << 24),
                      parse_options=pc.ParseOptions(newlines_in_values=True),
                      convert_options=pc.ConvertOptions(strings_can_be_null=True))
    df = tbl.to_pandas()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df = df[df.text.notna()][KEEP].reset_index(drop=True)
    df.to_parquet(cache)
    log.info("loaded and cached %d narratives in %.0fs", len(df), time.time() - t)
    return df


def check_narratives(df: pd.DataFrame, cfg: dict) -> None:
    """Input check: fail loudly if the data does not match what the model assumes."""
    missing = set(KEEP) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df["text"].isna().any() or df["product"].isna().any():
        raise ValueError("narrative or product is empty for some rows")
    #quirk 1: each side of the change date must only use its own taxonomy
    before = df["date"] < cfg["taxonomy_change"]
    bad_old = set(df.loc[before, "product"]) - OLD_LABELS
    bad_new = set(df.loc[~before, "product"]) - NEW_LABELS
    if bad_old or bad_new:
        raise ValueError(f"labels outside the expected taxonomy: before {sorted(bad_old)}, after {sorted(bad_new)}")


def add_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["taxonomy"] = np.where(df.date < cfg["taxonomy_change"], "old (to 23 Apr 2017)", "new (from 24 Apr 2017)")
    df["product_new"] = [crosswalk(p, s) for p, s in zip(df["product"], df["sub_product"])]
    return df


def split_masks(df: pd.DataFrame, cfg: dict):
    tr = (df.date >= cfg["train_start"]) & (df.date < cfg["train_end"])
    va = (df.date >= cfg["train_end"]) & (df.date < cfg["valid_end"])
    te = (df.date >= cfg["taxonomy_change"]) & (df.date < cfg["test_end"])
    return tr, va, te
