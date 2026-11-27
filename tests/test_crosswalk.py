from complaint_triage.crosswalk import NEW_LABELS, OLD_LABELS, crosswalk


def test_every_old_label_maps_into_new_taxonomy():
    assert all(crosswalk(p, "") in NEW_LABELS for p in OLD_LABELS)


def test_consumer_loan_split_uses_sub_product():
    assert crosswalk("Consumer Loan", "Vehicle loan") == "Vehicle loan or lease"
    assert crosswalk("Consumer Loan", "Installment loan") == "Payday loan, title loan, or personal loan"


def test_new_labels_pass_through():
    assert crosswalk("Mortgage", None) == "Mortgage"
    assert all(crosswalk(p, None) == p for p in NEW_LABELS)
