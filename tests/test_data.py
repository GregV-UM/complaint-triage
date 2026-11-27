import pytest

from complaint_triage.data import check_narratives, split_masks


def test_check_passes_on_clean_data(tiny, cfg):
    check_narratives(tiny, cfg)


def test_check_fails_on_old_label_after_change(tiny, cfg):
    bad = tiny.copy()
    after = bad.index[bad.date >= cfg["taxonomy_change"]][0]
    bad.loc[after, "product"] = "Credit card"
    with pytest.raises(ValueError, match="taxonomy"):
        check_narratives(bad, cfg)


def test_check_fails_on_missing_column(tiny, cfg):
    with pytest.raises(ValueError, match="missing"):
        check_narratives(tiny.drop(columns="text"), cfg)


def test_splits_do_not_overlap_and_respect_the_change(tiny, cfg):
    tr, va, te = split_masks(tiny, cfg)
    assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
    assert (tiny.loc[va, "date"] < cfg["taxonomy_change"]).all()
    assert (tiny.loc[te, "date"] >= cfg["taxonomy_change"]).all()
