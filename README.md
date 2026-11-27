# Complaint triage (ARI3217 Task 03)

Routes CFPB consumer complaint narratives to a product team with the given TF-IDF and linear SVM model, evaluated forward in time across the CFPB taxonomy change of 24 April 2017.

## Data

Kaggle `selener/consumer-complaint-database` (CFPB Consumer Complaint Database, May 2019 snapshot, US Government Works). Download the zip from Kaggle and unzip `rows.csv` into `data/raw/`. The data is not committed, and no narrative text may be added to this repository.

## Splits

- Train: 1 Mar 2015 to 31 Dec 2016 (132,581 narratives, old taxonomy)
- Validation: 1 Jan 2017 to 23 Apr 2017 (31,495, old taxonomy)
- Test: 24 Apr 2017 to 31 Dec 2018 (202,156, new taxonomy)

## Run

    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 -m pip install -e .
    cp env.example .env        # then set DATA_DIR
    python3 -m pytest -q
    triage-train               # writes models/router.joblib and models/metrics.json

Expected: validation accuracy 0.858, macro-F1 0.649; test accuracy 0.306 untouched, 0.764 crosswalked predictions, 0.793 retrained (macro-F1 0.726). Tolerance 0.005 on metrics, exact on row counts.
