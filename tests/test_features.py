import pytest

from complaint_triage import features


def test_issue_never_reaches_the_features():
    assert "issue" not in features.FEATURE_COLUMNS
    assert not features.FORBIDDEN_COLUMNS & set(features.FEATURE_COLUMNS)


def test_feature_text_fails_if_issue_is_added(tiny, monkeypatch):
    monkeypatch.setattr(features, "FEATURE_COLUMNS", ["text", "issue"])
    with pytest.raises(ValueError, match="downstream"):
        features.feature_text(tiny)
