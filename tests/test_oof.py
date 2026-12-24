import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import KFold

from lattice.evaluate.oof import oof_predict


X = np.arange(6)[:, None]
y = np.arange(6)


def test_group_holdout_and_refit():
    model = DummyRegressor()
    result = oof_predict(model, X, y, cv=3, groups=y // 2, refit=True)
    for i in y:
        np.testing.assert_allclose(result.predictions[i], y[y // 2 != i // 2].mean())
        assert result.fold[i] == result.fold[i ^ 1]
    assert not hasattr(model, "constant_")
    assert result.estimator.predict(X)[0] == 2.5


def test_missing_class_alignment():
    out = oof_predict(DummyClassifier(), X, list("zzaabb"), cv=KFold(3))
    np.testing.assert_array_equal(out.classes, ["a", "b", "z"])
    np.testing.assert_allclose(out.predictions[::2], [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]])


@pytest.mark.parametrize("valid", [[0], [1, 1], [1, -1], [6], [1.5], [], [1]])
def test_invalid_partitions(valid):
    class Split:
        def split(self, *args):
            yield [0], valid

    with pytest.raises(ValueError):
        oof_predict(DummyRegressor(), X, y, cv=Split())


def test_reject_crossing_groups_and_misalignment():
    class Crossed:
        def split(self, *args):
            yield [0, 1, 2], [3, 4, 5]

    with pytest.raises(ValueError, match="group"):
        oof_predict(DummyRegressor(), X, y, cv=Crossed(), groups=y % 2)
    with pytest.raises(ValueError, match="indices"):
        oof_predict(DummyRegressor(), pd.DataFrame(X), pd.Series(y)[::-1])


def test_reject_frozen_estimator():
    class Frozen(DummyRegressor):
        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="cloneable"):
        oof_predict(Frozen().fit(X, y), X, y, cv=2)


def test_reject_nonfinite_output():
    class Bad(DummyRegressor):
        def predict(self, X):
            return np.full(len(X), np.nan)

    with pytest.raises(ValueError, match="finite"):
        oof_predict(Bad(), X, y, cv=2)


def test_fold_local_pipeline_and_target_column():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(StandardScaler(), DummyRegressor())
    out = oof_predict(pipeline, X, y, cv=KFold(2))
    np.testing.assert_array_equal(out.predictions, [4, 4, 4, 1, 1, 1])
    frame = pd.DataFrame({"y": y})
    with pytest.raises(ValueError, match="target column"):
        oof_predict(pipeline, frame, frame.y)


def test_frozen_pipeline_component():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class FrozenScaler(StandardScaler):
        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="frozen"):
        oof_predict(make_pipeline(FrozenScaler().fit(X), DummyRegressor()), X, y)


@pytest.mark.parametrize("groups", [[1, 1.0, "b", "b", "c", "c"], [np.nan, "a", "b", "c", "d", "d"]])
def test_groups_are_checked_before_coercion(groups):
    with pytest.raises(ValueError, match="group"):
        oof_predict(DummyRegressor(), X[:6], np.arange(6), cv=2, groups=groups)


def test_reject_target_view_but_allow_disjoint_columns():
    table = np.arange(24).reshape(12, 2)
    with pytest.raises(ValueError, match="target column"):
        oof_predict(DummyRegressor(), table, table[:, 0], cv=2)
    result = oof_predict(DummyRegressor(), table[:, :1], table[:, 1], cv=2)
    assert len(result.predictions) == 12


def test_reject_ambiguous_class_labels():
    with pytest.raises(ValueError, match="types"):
        oof_predict(DummyClassifier(), np.eye(8), [1, "1", 2, "2"] * 2, cv=2)



def test_mixed_frame_cannot_hide_a_shared_numeric_column():
    table = pd.DataFrame({"x": np.arange(6), "name": list("abcdef")})
    with pytest.raises(ValueError, match="target column"):
        oof_predict(DummyRegressor(), table, table.x.to_numpy(copy=False), cv=2)
    safe = oof_predict(DummyRegressor(), table[["name"]], table.x, cv=2)
    assert len(safe.predictions) == 6


@pytest.mark.parametrize("side", [0, 1])
def test_reject_masked_fold_positions(side):
    class Partition:
        def split(self, X, y, groups):
            for train, valid in KFold(2).split(X):
                pair = [np.ma.array(train, mask=False), np.ma.array(valid, mask=False)]
                pair[side].mask[0] = True
                yield pair

    with pytest.raises(ValueError, match="Masked fold"):
        oof_predict(DummyClassifier(), X, y % 2, cv=Partition())


def test_duplicate_row_ids_cannot_hide_a_reversal():
    frame = pd.DataFrame(X, index=[0] * len(y))
    with pytest.raises(ValueError, match="unique"):
        oof_predict(DummyClassifier(), frame, pd.Series(y % 2, index=frame.index)[::-1], cv=2)
