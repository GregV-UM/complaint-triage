import numpy as np
import pandas as pd
import pytest

from complaint_triage.config import load_config

WORDS = {
    "Mortgage": "mortgage escrow servicer foreclosure",
    "Debt collection": "collector harass calls owe",
    "Credit card": "card interest annual fee",
    "Credit card or prepaid card": "card interest annual fee",
}


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["data_dir"] = tmp_path
    c["model_dir"] = tmp_path / "models"
    return c


@pytest.fixture
def tiny(cfg):
    """A small seeded frame in the notebook's shape, spanning train, validation and test."""
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for i in range(600):
        date = pd.Timestamp("2015-06-01") + pd.Timedelta(days=int(rng.integers(0, 1200)))
        old = date < cfg["taxonomy_change"]
        product = rng.choice(["Mortgage", "Debt collection", "Credit card" if old else "Credit card or prepaid card"])
        text = " ".join([WORDS[product]] * 6 + list(rng.choice(["the", "bank", "xxxx", "account"], 5)))
        rows.append({"complaint_id": i, "date": date, "product": product, "sub_product": None,
                     "issue": f"{product} issue", "sub_issue": None, "text": text, "company": "Bank",
                     "state": "NY", "channel": "Web", "response": "Closed", "timely": "Yes",
                     "disputed": None, "tags": None})
    return pd.DataFrame(rows)
