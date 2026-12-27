import pandas as pd
import pytest

from src.data_ingestion import normalize_provider_labels
from src.provider_feature_engineering import join_claims_with_beneficiary
from src.rag_claim_review import _risk_level
from src.utils import get_risk_level


def test_mixed_binary_encodings_are_preserved():
    original = pd.DataFrame({" provider ": ["p1", "p2", "p3", "p4"],
                             "PotentialFraud": [" YES ", "no", 1, 0]})
    result = normalize_provider_labels(original)
    assert result["PotentialFraud"].tolist() == [1, 0, 1, 0]
    assert original.iloc[0, 1] == " YES "


@pytest.mark.parametrize("label", [None, "unknown", 0.5, -1, 2])
def test_unknown_outcomes_are_not_negative_examples(label):
    with pytest.raises(ValueError, match="PotentialFraud"):
        normalize_provider_labels(pd.DataFrame({"Provider": ["p"], "PotentialFraud": [label]}))


def test_duplicate_records_cannot_multiply_claims():
    with pytest.raises(ValueError, match="unique"):
        normalize_provider_labels(pd.DataFrame({"Provider": ["p", "p "], "PotentialFraud": [0, 1]}))
    with pytest.raises(pd.errors.MergeError):
        join_claims_with_beneficiary(pd.DataFrame({"BeneID": ["b"]}),
                                     pd.DataFrame({"BeneID": ["b", "b"]}), "test")


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), -1, 1.1])
def test_invalid_scores_are_not_labeled_low_risk(score):
    assert get_risk_level(score) == "Unknown"
    with pytest.raises(ValueError, match="risk score"):
        _risk_level(score)
