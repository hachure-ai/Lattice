"""Conditional imputation for numeric and categorical tabular features."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeClassifier, LatticeRegressor


class LatticeImputer(TransformerMixin, BaseEstimator):
    """Impute selected columns from the other observed columns.

    Use column names for DataFrames and integer column indices for arrays.
    If ``columns`` is omitted, fit an imputer for each column with missing
    values in the training input. Select columns explicitly when new data may
    have missing values in columns that were complete at fit time.
    Each column is estimated using the original input, so results do not
    depend on the order in which columns are filled. DataFrame labels are
    preserved; imputed numeric columns use floating-point values.
    """

    def __init__(self, *, columns=None, categorical_features=None, regressor=None, classifier=None):
        self.columns = columns
        self.categorical_features = categorical_features
        self.regressor = regressor
        self.classifier = classifier

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X
        else:
            array = np.asarray(X, dtype=object)
            if array.ndim != 2:
                raise ValueError("X must be a two-dimensional table.")
            frame = pd.DataFrame(array).infer_objects()
        if not frame.columns.is_unique:
            raise ValueError("X must have unique column names.")
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            raise ValueError("X must contain at least one row and one column.")
        return frame

    @staticmethod
    def _typed(frame: pd.DataFrame, categorical) -> pd.DataFrame:
        return pd.DataFrame({
            column: frame[column].astype("category") if column in categorical
            else pd.to_numeric(frame[column]).astype("float64")
            for column in frame.columns
        }, index=frame.index)

    def fit(self, X, y=None):
        """Fit one conditional model for each selected column."""
        frame = self._frame(X)
        selected = (
            pd.Index(self.columns) if self.columns is not None else frame.columns[frame.isna().any()]
        )
        if self.categorical_features is None:
            categorical = pd.Index([
                column for column, dtype in frame.dtypes.items()
                if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            ])
        else:
            categorical = pd.Index(self.categorical_features)
        for columns in (selected, categorical):
            if not columns.is_unique or not columns.isin(frame.columns).all():
                raise ValueError("Column selections must contain unique labels present in X.")
        if selected.size and frame.loc[:, selected].isna().all().any():
            raise ValueError("Each selected column must have at least one observed training value.")

        typed = self._typed(frame, categorical) if selected.size else frame
        models, constants = {}, {}
        for column in selected:
            observed = ~typed[column].isna()
            labels = typed.loc[observed, column]
            is_categorical = column in categorical
            if labels.nunique() == 1 or typed.shape[1] == 1:
                constants[column] = labels.mode().iloc[0] if is_categorical else labels.median()
                continue

            template = self.classifier if is_categorical else self.regressor
            if template is None:
                model = LatticeClassifier() if is_categorical else LatticeRegressor()
            else:
                model = clone(template)
            model.fit(typed.loc[observed].drop(columns=column), labels.to_numpy())
            models[column] = model

        self.columns_ = selected
        self.categorical_features_ = categorical
        self.input_columns_ = frame.columns.copy()
        self.models_ = models
        self.constants_ = constants
        return self

    def transform(self, X):
        """Return a table with the missing cells in fitted columns filled."""
        check_is_fitted(self, "columns_")
        frame = self._frame(X)
        if not frame.columns.equals(self.input_columns_):
            raise ValueError("Transform columns must match the fit columns in order.")
        result = frame.copy()
        needed = [column for column in self.columns_ if frame[column].isna().any()]
        typed = self._typed(frame, self.categorical_features_) if any(
            column in self.models_ for column in needed
        ) else frame
        for column in needed:
            missing = frame[column].isna().to_numpy()
            if column in self.models_:
                predicted = self.models_[column].predict(typed.loc[missing].drop(columns=column))
            else:
                predicted = np.repeat(self.constants_[column], missing.sum())
            predicted = np.asarray(predicted)
            if predicted.shape != (missing.sum(),) or pd.isna(predicted).any():
                raise ValueError("The estimator must return one observed value per missing cell.")
            result_column = result[column]
            if column not in self.categorical_features_:
                result_column = pd.to_numeric(result_column).astype("float64")
            elif isinstance(result_column.dtype, pd.CategoricalDtype):
                new_categories = pd.Index(predicted).difference(result_column.cat.categories)
                if len(new_categories):
                    result_column = result_column.cat.add_categories(new_categories)
            result_column = result_column.copy()
            result_column.iloc[np.flatnonzero(missing)] = predicted
            result[column] = result_column
        return result if isinstance(X, pd.DataFrame) else result.to_numpy()
