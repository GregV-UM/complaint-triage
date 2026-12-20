#the pipeline as a program (session 05): make ci runs lint, tests, data validation and the gate, in that order
#recipes start with ">" instead of a tab
.RECIPEPREFIX = >
C ?= retrained_crosswalked_labels

.PHONY: install lint test validate gate candidate ci

install:
> python -m pip install -r requirements.txt
> python -m pip install --no-deps -e ".[dev]"

lint:
> ruff check src tests

test:
> pytest -q

validate:
> complaint-validate

gate:
> complaint-gate

candidate:
> python scripts/set_candidate.py $(C)

ci: lint test validate gate
