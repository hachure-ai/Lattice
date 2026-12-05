"""Calendar and elapsed-time features for datetime columns."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


_SUFFIXES = (
    "elapsed_days", "day_sin", "day_cos", "week_sin", "week_cos", "year_sin", "year_cos", "missing",
)


class DateTimeColumnEncoder(TransformerMixin, BaseEstimator):
    """Replace timestamp columns with elapsed time and cyclic calendar features.

    Timestamp strings are parsed with per-element format inference. Timezone-
    aware values are converted to UTC; naive values are interpreted as UTC.
    Elapsed time is measured from the earliest observed fit timestamp in each
    column. Missing timestamps produce NaN time features and a missing flag.
    Install the ``temporal`` extra for pandas support.
    """

    def __init__(self, columns, *, errors: str = "raise"):
        self.columns = columns
        self.errors = errors

    @staticmethod
    def _table(X):
        if not isinstance(X, pd.DataFrame) or not len(X):
            raise ValueError("X must be a nonempty pandas DataFrame.")
        if not X.columns.is_unique or not all(isinstance(name, str) for name in X.columns):
            raise ValueError("DataFrame columns must have unique string names.")
        return X

    def fit(self, X, y=None):
        """Record the schema and training origins without using future rows."""
        frame = self._table(X)
        columns = (self.columns,) if isinstance(self.columns, str) else tuple(self.columns)
        if not columns or len(set(columns)) != len(columns) or any(column not in frame for column in columns):
            raise ValueError("columns must identify distinct datetime columns in X.")
        if self.errors not in ("raise", "coerce"):
            raise ValueError("errors must be 'raise' or 'coerce'.")
        origins = {
            column: pd.to_datetime(frame[column], utc=True, format="mixed", errors=self.errors).min()
            for column in columns
        }
        names = list(frame.drop(columns=list(columns)).columns)
        names.extend(f"{column}__{suffix}" for column in columns for suffix in _SUFFIXES)
        if len(set(names)) != len(names):
            raise ValueError("Generated feature names overlap with another output column.")

        self.origins_ = origins
        self.errors_ = self.errors
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.feature_names_out_ = np.asarray(names, dtype=object)
        self.n_features_in_ = len(frame.columns)
        return self

    def transform(self, X) -> pd.DataFrame:
        """Encode timestamps and preserve the other columns and row index."""
        check_is_fitted(self, "origins_")
        frame = self._table(X)
        if not np.array_equal(frame.columns, self.feature_names_in_):
            raise ValueError("Transform columns must match the fit columns in order.")

        blocks = [frame.drop(columns=list(self.origins_))]
        for column, origin in self.origins_.items():
            time = pd.to_datetime(frame[column], utc=True, format="mixed", errors=self.errors_)
            day_fraction = (time - time.dt.normalize()).dt.total_seconds().to_numpy() / 86_400
            week_fraction = (time.dt.dayofweek.to_numpy() + day_fraction) / 7
            year_length = np.where(time.dt.is_leap_year.to_numpy(), 366, 365)
            year_fraction = (time.dt.dayofyear.to_numpy() - 1 + day_fraction) / year_length
            angles = np.pi * 2 * np.column_stack((day_fraction, week_fraction, year_fraction))

            elapsed = (
                np.full(len(time), np.nan) if pd.isna(origin)
                else (time - origin).dt.total_seconds().to_numpy() / 86_400
            )
            features = {f"{column}__elapsed_days": elapsed}
            for index, period in enumerate(("day", "week", "year")):
                features[f"{column}__{period}_sin"] = np.sin(angles[:, index])
                features[f"{column}__{period}_cos"] = np.cos(angles[:, index])
            features[f"{column}__missing"] = time.isna().to_numpy(dtype=np.int8)
            blocks.append(pd.DataFrame(features, index=frame.index))
        return pd.concat(blocks, axis=1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output names in transform column order."""
        check_is_fitted(self, "feature_names_out_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("input_features must match the fitted columns in order.")
        return self.feature_names_out_.copy()
