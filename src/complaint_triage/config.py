import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

#paths are relative to the folder the command runs from (the project folder, or /app in the image)
PROJECT_ROOT = Path.cwd()


def load_config(path=None) -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    path = Path(path) if path else PROJECT_ROOT / "config" / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ["taxonomy_change", "train_start", "train_end", "test_end"]:
        cfg[key] = pd.Timestamp(cfg[key])
    #validation runs from train_end up to the taxonomy change
    cfg["valid_end"] = cfg["taxonomy_change"]
    cfg["data_dir"] = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
    cfg["model_dir"] = PROJECT_ROOT / cfg["model_dir"]
    return cfg
