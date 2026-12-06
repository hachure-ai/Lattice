"""Character n-gram features for text columns in pandas DataFrames."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


class TextColumnEncoder(TransformerMixin, BaseEstimator):
    """Replace selected text columns with bounded numeric TF-IDF features.

    Fit a character n-gram vocabulary for each selected column. Use a low-rank
    projection when the vocabulary exceeds the per-column output budget.
    Missing or blank text is represented by zeros. Other columns keep their
    values and dtypes. Install the ``text`` extra to use pandas support.
    """

    def __init__(self, columns, *, n_components: int = 16, max_features: int = 4096, random_state=42):
        self.columns = columns
        self.n_components = n_components
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def _table(X):
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X must be a nonempty pandas DataFrame.")
        if not X.columns.is_unique or not all(isinstance(name, str) for name in X.columns):
            raise ValueError("DataFrame columns must have unique string names.")
        return X

    @staticmethod
    def _documents(column):
        return column.astype("string").fillna("").str.strip()

    def fit(self, X, y=None):
        """Learn vocabulary and projection from the fit rows."""
        frame = self._table(X)
        columns = (self.columns,) if isinstance(self.columns, str) else tuple(self.columns)
        if not columns or len(set(columns)) != len(columns) or any(name not in frame for name in columns):
            raise ValueError("columns must identify distinct text columns in X.")
        for size in (self.n_components, self.max_features):
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
                raise ValueError("n_components and max_features must be positive integers.")

        encoders = {}
        output_names = list(frame.drop(columns=list(columns)).columns)
        for column in columns:
            documents = self._documents(frame[column])
            vectorizer = reducer = None
            width = 1
            if documents.ne("").any():
                vectorizer = TfidfVectorizer(
                    analyzer="char", ngram_range=(1, 3), max_features=self.max_features,
                )
                matrix = vectorizer.fit_transform(documents)
                width = min(matrix.shape[1], self.n_components)
                if matrix.shape[1] > width and documents.str.lower().nunique() > 1:
                    width = min(width, len(frame) - 1)
                    reducer = TruncatedSVD(n_components=width, random_state=self.random_state)
                    reducer.fit(matrix)
            names = [f"{column}__text_{index}" for index in range(width)]
            encoders[column] = (vectorizer, reducer, names)
            output_names.extend(names)

        if len(set(output_names)) != len(output_names):
            raise ValueError("Generated feature names overlap with another output column.")
        self.encoders_ = encoders
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.feature_names_out_ = np.asarray(output_names, dtype=object)
        self.n_features_in_ = len(frame.columns)
        return self

    def transform(self, X) -> pd.DataFrame:
        """Encode text with the fitted vocabulary and keep non-text columns."""
        check_is_fitted(self, "encoders_")
        frame = self._table(X)
        if not np.array_equal(frame.columns, self.feature_names_in_):
            raise ValueError("Transform columns must match the fit columns in order.")
        blocks = [frame.drop(columns=list(self.encoders_))]
        for column, (vectorizer, reducer, names) in self.encoders_.items():
            if vectorizer is None:
                features = np.zeros((len(frame), len(names)))
            else:
                matrix = vectorizer.transform(self._documents(frame[column]))
                features = reducer.transform(matrix) if reducer is not None else matrix[:, :len(names)].toarray()
            blocks.append(pd.DataFrame(features, columns=names, index=frame.index))
        return pd.concat(blocks, axis=1)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output column names in transform order."""
        check_is_fitted(self, "feature_names_out_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("input_features must match the fit columns in order.")
        return self.feature_names_out_.copy()
