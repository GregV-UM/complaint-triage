#version 1.0.0 is the mapping exactly as given in the notebook (Trap 2 not fixed yet)
CROSSWALK_VERSION = "1.0.0"
OLD_TAXONOMY_VERSION = "cfpb-pre-2017-04-24"
NEW_TAXONOMY_VERSION = "cfpb-2017-04-24"

OLD_LABELS = frozenset({
    "Bank account or service", "Consumer Loan", "Credit card", "Credit reporting", "Money transfers",
    "Other financial service", "Payday loan", "Prepaid card", "Virtual currency",
    "Debt collection", "Mortgage", "Student loan",
})
NEW_LABELS = frozenset({
    "Checking or savings account", "Credit card or prepaid card",
    "Credit reporting, credit repair services, or other personal consumer reports",
    "Money transfer, virtual currency, or money service", "Payday loan, title loan, or personal loan",
    "Vehicle loan or lease", "Debt collection", "Mortgage", "Student loan",
})

OLD_TO_NEW = {
    "Bank account or service": "Checking or savings account",
    "Credit card": "Credit card or prepaid card",
    "Prepaid card": "Credit card or prepaid card",
    "Credit reporting": "Credit reporting, credit repair services, or other personal consumer reports",
    "Money transfers": "Money transfer, virtual currency, or money service",
    "Virtual currency": "Money transfer, virtual currency, or money service",
    "Other financial service": "Money transfer, virtual currency, or money service",
    "Payday loan": "Payday loan, title loan, or personal loan",
}


def crosswalk(product: str, sub_product) -> str:
    """Map an old-taxonomy product label to the new taxonomy. Labels already in the new taxonomy pass through."""
    if product == "Consumer Loan":
        return "Vehicle loan or lease" if str(sub_product).startswith("Vehicle") else "Payday loan, title loan, or personal loan"
    return OLD_TO_NEW.get(product, product)


def crosswalk_prediction(label: str) -> str:
    """Fix 1 in the notebook: map a predicted old label without a sub-product (Consumer Loan stays unresolved)."""
    return OLD_TO_NEW.get(label, label)
