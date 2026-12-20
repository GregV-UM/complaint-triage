"""data validation: the committed holdout, the candidate's predictions, and the raw narratives when present

exit code 1 if any check fails
"""
import logging
import sys

import pandas as pd
import pandera.pandas as pa

from complaint_triage import crosswalk as cw
from complaint_triage.config import PROJECT_ROOT, load_config
from complaint_triage.data import check_narratives
from complaint_triage.evaluate import CANDIDATE
from complaint_triage.logging_setup import setup_logging

log = logging.getLogger(__name__)

PREDICTIONS = pa.DataFrameSchema({
    "complaint_id": pa.Column(int, unique=True),
    "predicted": pa.Column(str, nullable=False),
}, strict=True)


def holdout_schema(cfg):
    #every row inside the holdout window, every label in the new taxonomy, one row per complaint
    return pa.DataFrameSchema({
        "complaint_id": pa.Column(int, unique=True),
        "date": pa.Column("datetime64[ns]", [pa.Check.ge(pd.Timestamp(cfg["holdout_start"])), pa.Check.lt(cfg["test_end"])],
                          coerce=True),
        "product": pa.Column(str, pa.Check.isin(sorted(cw.NEW_LABELS))),
    }, strict=True)


def check(schema, path) -> bool:
    try:
        schema.validate(pd.read_csv(path), lazy=True)
        log.info("%s: valid", path.name)
        return True
    except FileNotFoundError:
        log.error("%s not found", path)
    except pa.errors.SchemaErrors as err:
        log.error("%s failed validation:\n%s", path.name, err.failure_cases.head(20).to_string())
    return False


def main():
    setup_logging()
    cfg = load_config()
    ok = check(holdout_schema(cfg), PROJECT_ROOT / cfg["holdout_path"])
    ok = check(PREDICTIONS, CANDIDATE) and ok
    cache = cfg["data_dir"] / "processed" / "cfpb_narratives.parquet"
    if cache.exists():
        try:
            check_narratives(pd.read_parquet(cache), cfg)
            log.info("raw narratives: valid")
        except ValueError as err:
            log.error("raw narratives failed validation: %s", err)
            ok = False
    else:
        log.info("raw narratives not present (as in ci): skipped")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
