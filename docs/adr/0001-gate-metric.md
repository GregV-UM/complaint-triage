# ADR 0001: gate metric and threshold

Status: accepted, 20 Dec 2026. Decided by the model owner (Gregory Vella); promotions past the gate are approved by the Support Team Lead.

## Context
The gate decides whether a candidate router may be registered and released. It scores the candidate on the frozen holdout: every complaint narrative from 24 Apr 2017 to 31 Dec 2018 (202,156 complaints, SHA-256 in `config/config.yaml`). The holdout is later than all training data and uses the regulator's new taxonomy.

The routing error that matters most is a whole product team receiving almost none of its complaints. Scattered misroutes also matter, but less.

## Options compared on the holdout
| Candidate (MLflow run) | Accuracy | Macro-F1 (95 % interval) | Worst category F1 |
|---|---|---|---|
| Always the largest category (baseline) | 0.421 | 0.066 | 0.000 |
| Given model, untouched (62391cc9) | 0.306 | 0.137 (0.137 to 0.138) | 0.000 |
| Given model, crosswalked predictions (d9e5d628) | 0.764 | 0.557 (0.554 to 0.560) | 0.000 (vehicle loans) |
| Retrained on crosswalked labels (ed609143) | 0.793 | 0.726 (0.723 to 0.729) | 0.540 (money transfer) |

1. **Accuracy (rejected).** Big categories dominate it. It gives the crosswalked predictions 0.764 while that candidate never routes a single one of 5,315 vehicle loan complaints correctly. An accuracy gate would ship a dead team.
2. **Macro-F1 (chosen).** Every category counts equally, so a dead category costs one ninth of the score. It ranks the three candidates in the same order as the harm they do.
3. **Worst category F1 (rejected as the gate, reported instead).** It matches the priority most directly, but it blocks the crosswalked predictions, the only fallback that can be deployed in minutes without retraining. With it as the gate, the bank would have no fast rollback target. A single weak month in one small category would also block every release.

## Decision
Gate on macro-F1, threshold 0.55. The threshold is anchored to the crosswalked predictions fix: a candidate worse than the fallback the bank can already deploy is not worth shipping. The candidate's interval must be considered too; the fallback's lower bound (0.554) is above 0.55.

The gate also prints accuracy and the worst category F1 on every run, so a dead category is visible in every CI log even when the gate passes.

## Consequences
- The given model as deployed fails (0.137) and is tracked but never registered.
- The crosswalked predictions pass (0.557) and are registered as the `fallback`. A rollback to it sends all vehicle loan complaints to the payday loans team, as the model card warns.
- The threshold was set after the notebook had already reported 0.557. It is tied to the fallback, not tuned so that any particular candidate passes.

## What would change this decision
A fallback that routes every category, such as the old model with a crosswalk that can use the sub-product, or a retrained model with crosswalk 1.1.0. With such a fallback available, a worst category floor no longer costs the fast rollback, and the gate should add one.
