import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from lattice.ensemble.oof_ensemble import fit_oof_ensemble


X = np.arange(12)[:, None]
y = 2 * X.ravel() + 3


def test_disjoint_groups_and_full_refit():
    models = [DummyRegressor(), LinearRegression()]
    groups = X.ravel() // 4
    out = fit_oof_ensemble(models, X, y, cv=3, groups=groups)
    for i, group in enumerate(groups):
        assert out.predictions[i, 0] == y[groups != group].mean()
    np.testing.assert_allclose(out.predictions[:, 1], y, atol=1e-10)
    np.testing.assert_allclose(out.ensemble.predict(X), y, atol=1e-6)
    assert out.diagnostics.fitted_loss <= out.diagnostics.uniform_loss
    assert not hasattr(models[1], "coef_")


def test_missing_classes_and_shared_partitions():
    labels = np.repeat(["z", "a", "b"], 4)
    out = fit_oof_ensemble([DummyClassifier(), DecisionTreeClassifier()], X, labels, cv=3, groups=labels)
    assert out.predictions.shape == (12, 2, 3)
    np.testing.assert_allclose(out.predictions.sum(axis=2), 1)
    np.testing.assert_allclose(out.predictions[:4, :, 2], 0)
    np.testing.assert_array_equal(out.ensemble.classes_, ["a", "b", "z"])


@pytest.mark.parametrize("models", [[], [DummyRegressor(), DummyClassifier()]])
def test_invalid_models(models):
    with pytest.raises(ValueError):
        fit_oof_ensemble(models, X, y)


def test_frozen_and_misaligned():
    class Frozen(DummyRegressor):
        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="cloneable"):
        fit_oof_ensemble([Frozen()], X, y)
    with pytest.raises(ValueError, match="indices"):
        fit_oof_ensemble([DummyRegressor()], pd.DataFrame(X), pd.Series(y)[::-1])


def test_leaked_feature_and_one_member_pipeline():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = [make_pipeline(StandardScaler(), DummyRegressor())]
    frame = pd.DataFrame({"target": y})
    with pytest.raises(ValueError, match="target column"):
        fit_oof_ensemble(models, frame, frame.target)
    result = fit_oof_ensemble(models, X, y)
    np.testing.assert_allclose(result.diagnostics.weights, [1.])


@pytest.mark.parametrize("groups", [[1, 1.0, "b", "b", "c", "c"], [np.nan, "a", "b", "c", "d", "d"]])
def test_groups_are_checked_before_coercion(groups):
    with pytest.raises(ValueError, match="group"):
        fit_oof_ensemble([DummyRegressor()], X[:6], np.arange(6), cv=2, groups=groups)


def test_reject_target_view_but_allow_disjoint_columns():
    table = np.arange(24).reshape(12, 2)
    with pytest.raises(ValueError, match="target column"):
        fit_oof_ensemble([DummyRegressor()], table, table[:, 0], cv=2)
    result = fit_oof_ensemble([DummyRegressor()], table[:, :1], table[:, 1], cv=2)
    assert len(result.predictions) == 12


def test_reject_ambiguous_class_labels():
    with pytest.raises(ValueError, match="types"):
        fit_oof_ensemble([DummyClassifier()], np.eye(8), [1, "1", 2, "2"] * 2, cv=2)


def test_ensemble_cannot_strip_masks_or_ambiguous_row_indices():
    from lattice.adapt.prior_correction import PriorCorrectionClassifier

    members = [PriorCorrectionClassifier(DummyClassifier()), DummyClassifier()]
    labels = np.arange(len(X)) % 2
    with pytest.raises(ValueError, match="Masked"):
        fit_oof_ensemble(members, X, np.ma.array(labels, mask=labels == 1), cv=2)
    with pytest.raises(ValueError, match="Masked"):
        fit_oof_ensemble(members, X, labels, cv=2, groups=np.ma.masked_all(len(X)))
    frame = pd.DataFrame(X, index=[0] * len(y))
    with pytest.raises(ValueError, match="unique"):
        fit_oof_ensemble(members, frame, pd.Series(labels, index=frame.index), cv=2)
