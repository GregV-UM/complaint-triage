# Model card: complaint_router version 2

## Intended use
Suggests which product team should handle an incoming consumer complaint, from the complaint's free text. It is used by the bank's support team at intake. When the model is unsure, the complaint goes to a person with the top 3 categories and their scores.

It must never be used to decide anything that directly affects the customer: credit decisions, eligibility, whether or how fast a complaint is answered, or judging staff. Used for routing only, it is minimal risk under the EU AI Act; fed into credit decisions it would become high risk (Annex III point 5(b)).

## Data
- Source: CFPB Consumer Complaint Database (US Government Works). Only complaints whose narrative was published with the consumer's consent (29.9 % of complaints, all submitted through the web), with personal details masked as XXXX.
- Training: 132,581 narratives from 1 Mar 2015 to 31 Dec 2016, labels translated to the April 2017 taxonomy by crosswalk 1.0.0.
- Frozen holdout: all 202,156 narratives from 24 Apr 2017 to 31 Dec 2018, `holdout/holdout_manifest.csv`, SHA-256 `ea78ed02...` (full value in `config/config.yaml`). Never trained on.
- Lineage: MLflow run `ed6091436b524e6b9f8745f3dee13391`, Git commit `fe5d67c`; the run records the SHA-256 of the raw data and of the holdout.
- Model: TF-IDF (unigrams and bigrams, 300,000 features) and a linear SVM (C 0.5), as given in the task notebook.

## Metrics (frozen holdout)
| Metric | Version 2 | Baseline (always the largest category) |
|---|---|---|
| Macro-F1 (gate metric) | 0.726 (95 % interval 0.723 to 0.729) | 0.066 |
| Accuracy | 0.793 | 0.421 |
| Worst category F1 | 0.540 (Money transfer, virtual currency, or money service) | 0.000 |

Gate: macro-F1 at least 0.55, the score of the crosswalked predictions fix (see `docs/adr/0001-gate-metric.md`). On a random split the same recipe scores 0.806; that number is optimistic because 55 % of its test complaints come from after the change.

## Limitations
- Weakest categories: money transfer (F1 0.540), payday and personal loans (0.561), vehicle loans (0.623).
- Crosswalk 1.0.0 sends debt settlement and credit repair complaints to money transfer (Trap 2), which teaches that team's category the wrong examples.
- Trained only on web narratives written in 2015 and 2016. Complaints by phone or email, or written very differently, are not represented.
- Labels are chosen by the consumer, so some are wrong.
- The next change to the regulator's categories will break it again, as April 2017 broke the model before it.

## Monitoring
- Alert: the PSI of the predicted category mix against the training mix is above 0.25 in a month. It needs no labels. On the holdout it fired in 2 of 21 months: Sep 2017 (0.585, the Equifax breach) and Nov 2018 (0.277). An alert means investigate, not retrain: Sep 2017 was the model's best month (macro-F1 0.753).
- Retraining trigger, whichever comes first: the regulator publishes a new taxonomy (retrain before it takes effect); monthly macro-F1 on a labelled sample below 0.68 two months running; or worst category F1 below 0.45 two months running. The lowest values in 21 holdout months were 0.700 and 0.455.
- Not used for alerts: the PSI of the true category mix is above 0.25 in 18 of 21 months, because complaints have moved on since 2016 without hurting the model.
- Evidence: `docs/drift.png` and `docs/drift_monthly.csv`, MLflow run `244774447fbf430fbaea78ef72c4b32b`.

## Rollback
- `champion` is version 2. `fallback` is version 1 (the old model with crosswalked predictions; macro-F1 0.557).
- Promotions: the Support Team Lead approves, after consulting the model owner.
- Rollbacks: the engineer on call may move `champion` to the last approved version at once, without waiting, and reports it to the Support Team Lead the next working day.
- Model owner: Gregory Vella. Support Team Lead: approves promotions.
- When to roll back: two or more teams report misrouted complaints on the same day, or the monthly macro-F1 on the labelled sample falls below the gate threshold (0.55).
- How: `complaint-registry alias champion 1`, then `complaint-registry show` must list `champion` against version 1.
- Who tells the payday loans team: the engineer on call, by email to the payday loans team lead at the time of the rollback. Version 1 never predicts vehicle loans (F1 0.000), so all vehicle loan complaints will reach that team and must be passed on.
- Known gap: the API does not yet load the champion from the registry; it serves the model built into its image. Until it does, moving the alias records the decision but the live service keeps running version 2. The engineer on call must call the model owner, who builds and deploys the version 1 image. Planned fix: the API loads `complaint_router@champion` at start-up and reports the version it serves, so a rollback becomes the alias move plus `docker compose restart api`.
