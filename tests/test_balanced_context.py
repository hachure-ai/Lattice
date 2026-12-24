import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError

from lattice.context.balanced_context import BalancedContext
from lattice.context.context import ContextBudgetClassifier, ContextBudgetRegressor, select_context_indices


def test_balanced_training_positions_and_remainder():
    y = pd.Series(list("a" * 4 + "b" * 30 + "c" * 100), index=np.arange(134) + 50)
    X = pd.DataFrame({"x": np.arange(len(y))}, index=y.index)
    selector = BalancedContext(25, random_state=7)
    with pytest.raises(NotFittedError):
        selector.select()
    rows = selector.fit(X, y).select()
    assert len(rows) == 25 and np.all(np.diff(rows) > 0)
    assert y.iloc[rows].value_counts().sort_index().tolist() == [4, 11, 10]
    np.testing.assert_array_equal(rows, clone(selector).fit(X * 0, y).select())
    rows[:] = 0
    assert np.unique(selector.select()).size == 25
    np.testing.assert_array_equal(BalancedContext(140).fit(X, y).select(), np.arange(len(y)))


def test_allocation_against_one_slot_at_a_time():
    rng = np.random.RandomState(3)
    for _ in range(120):
        counts = rng.randint(1, 20, size=rng.randint(2, 10))
        y = rng.permutation(np.repeat(np.arange(len(counts)), counts))
        size = rng.randint(len(counts), len(y) + 2)
        expected = np.zeros_like(counts)
        for _ in range(min(size, len(y))):
            expected[np.argmin(np.where(expected < counts, expected, len(y)))] += 1
        rows = BalancedContext(size).fit(np.zeros((len(y), 1)), y).select()
        np.testing.assert_array_equal(np.bincount(y[rows]), expected)
        assert np.all(np.diff(rows) > 0)


@pytest.mark.parametrize("size", [True, 1.5, 0, -1, 2])
def test_invalid_budget(size):
    with pytest.raises(ValueError, match="max_rows"):
        BalancedContext(size).fit([[1], [2], [3]], ["x", "y", "z"])


@pytest.mark.parametrize("labels", [
    [1, 1, 1], [1, 2, None], [1, 2, np.nan], [1, 2, pd.NA], [1, "1", "a"],
    [1, 2, np.inf], [0.1, 0.2, 0.3], [[1], [2], [3]], np.ma.array([1, 0, 1], mask=[0, 1, 0]),
])
def test_invalid_labels(labels):
    with pytest.raises(ValueError):
        BalancedContext(3).fit(np.ones((3, 1)), labels)


def test_alignment_overlap_and_failed_refit():
    X = pd.DataFrame({"feature": [10, 20, 30], "label": [0, 1, 0]})
    y = X.label.copy()
    policy = BalancedContext(2).fit(X[["feature"]], y)
    with pytest.raises(ValueError, match="indices"):
        policy.fit(X, y[::-1])
    with pytest.raises(NotFittedError):
        policy.select()
    with pytest.raises(ValueError, match="target"):
        policy.fit(X, y)
    values = X.to_numpy()
    with pytest.raises(ValueError, match="target"):
        policy.fit(values, values[:, 1])
    with pytest.raises(ValueError, match="Masked"):
        policy.fit(np.ma.masked_all((3, 1)), y)


def test_context_classifier_preserves_default_and_supports_multiple_draws():
    y = np.array([0] * 6 + [1] * 54)
    X = np.arange(len(y))[:, None]
    original = ContextBudgetClassifier(DummyClassifier(), max_rows=10).fit(X, y)
    np.testing.assert_array_equal(original.context_indices_, select_context_indices(y, max_rows=10, stratify=True))
    model = clone(original).set_params(sampling="balanced", n_subsets=3).fit(X, y)
    assert len(model.estimators_) == 3
    for rows in model.context_indices_:
        np.testing.assert_array_equal(np.bincount(y[rows]), [5, 5])
    np.testing.assert_allclose(model.predict_proba(X[:1]), [[0.5, 0.5]])
    with pytest.raises(ValueError, match="sampling"):
        clone(model).set_params(sampling="auto").fit(X, y)
    with pytest.raises(ValueError, match="indices"):
        model.fit(pd.DataFrame(X), pd.Series(y)[::-1])
    with pytest.raises(NotFittedError):
        model.predict_proba(X)
    reg = ContextBudgetRegressor(DummyRegressor(), max_rows=10).fit(X, y)
    np.testing.assert_array_equal(reg.context_indices_, select_context_indices(y, max_rows=10))


@pytest.mark.parametrize("defect", ["broadcast", "not_normalized", "nonfinite", "complex", "wrong_index"])
def test_balanced_member_probabilities_are_checked_before_averaging(defect):
    class Malformed(DummyClassifier):
        def predict_proba(self, X):
            return {
                "broadcast": [[.5, .5]],
                "not_normalized": [[.1, .4]] * len(X),
                "nonfinite": [[np.nan, .5]] * len(X),
                "complex": np.full((len(X), 2), .5 + 1j),
                "wrong_index": pd.DataFrame([[.3, .7]] * len(X), index=X.index[::-1]),
            }[defect]

    X = pd.DataFrame({"x": np.arange(12)})
    model = ContextBudgetClassifier(Malformed(), sampling="balanced", n_subsets=2)
    model.fit(X, [0] * 8 + [1] * 4)
    with pytest.raises(ValueError):
        model.predict_proba(X.iloc[:3])


def test_align_member_probability_columns_by_label():
    class Reversed(DummyClassifier):
        def predict_proba(self, X):
            return pd.DataFrame({"a": [.9] * len(X), "b": [.1] * len(X)}, index=X.index)[["b", "a"]]

    X = pd.DataFrame({"x": np.arange(12)})
    model = ContextBudgetClassifier(Reversed(), sampling="balanced").fit(X, list("a" * 8 + "b" * 4))
    np.testing.assert_allclose(model.predict_proba(X.iloc[:1]), [[.9, .1]])
    assert model.predict(X.iloc[:1])[0] == "a"


@pytest.mark.parametrize("table", [
    np.empty((4, 0)), np.arange(4), np.ones((4, 1, 1)),
    pd.DataFrame(np.ones((4, 2)), columns=["a", "a"]),
])
def test_invalid_feature_table(table):
    with pytest.raises(ValueError):
        BalancedContext(2).fit(table, [0, 0, 1, 1])


def test_member_class_order_and_scores():
    class Scores(DummyClassifier):
        def predict_proba(self, X):
            p = np.where(self.classes_ == 1, .8, .2)
            return np.tile(p, (len(X), 1))

        def decision_function(self, X):
            return np.ones(len(X))

    X = [[i] for i in range(8)]
    model = ContextBudgetClassifier(Scores(), sampling="balanced", max_rows=4, n_subsets=2)
    model.fit(X, [0] * 6 + [1, 1])
    np.testing.assert_array_equal(model.decision_function(X[:2]), [1, 1])
    member = model.estimators_[1]
    member.classes_ = member.classes_[::-1]
    np.testing.assert_allclose(model.predict_proba(X[:1]), [[.2, .8]])
    with pytest.raises(ValueError, match="class order"):
        model.decision_function(X)
    member.classes_ = np.array([1, 2])
    with pytest.raises(ValueError, match="classes"):
        model.predict_proba(X)
