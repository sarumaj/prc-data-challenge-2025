"""Tests for ML utilities."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from prc_data_challenge.ml_utils import get_feature_importance, split_data


def test_split_data() -> None:
    """Test data splitting functionality."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    y = np.array([0, 1, 0, 1, 0])

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.4, random_state=42)

    assert len(X_train) == 3
    assert len(X_test) == 2
    assert len(y_train) == 3
    assert len(y_test) == 2


def test_get_feature_importance() -> None:
    """Test feature importance extraction."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y = np.array([0, 1, 0, 1])

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    feature_names = ["feature1", "feature2"]
    importances = get_feature_importance(model, feature_names)

    assert isinstance(importances, dict)
    assert len(importances) == 2
    assert "feature1" in importances
    assert "feature2" in importances
    assert all(isinstance(v, (float, np.floating)) for v in importances.values())


def test_get_feature_importance_no_attribute() -> None:
    """Test error handling when model lacks feature_importances_."""

    class DummyModel:
        pass

    model = DummyModel()
    with pytest.raises(ValueError, match="does not have feature_importances_"):
        get_feature_importance(model, ["feature1"])
