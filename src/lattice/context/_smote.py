"""Optional within-budget synthesis, fitted on retained training rows only."""

# Adapted for Lattice from TabKit (Apache-2.0), using imbalanced-learn.
# https://github.com/LAMDA-Tabular/TabKit/blob/728c8180d57bb0fc22886045f31a03d593eb3739/src/tabkit/ensemble/_smote.py
# https://imbalanced-learn.org/stable/over_sampling.html

from numbers import Integral

import numpy as np
from sklearn.preprocessing import StandardScaler


def _categorical_mask(X, indices):
    if indices is None:
        return None
    if np.ma.is_masked(indices) or isinstance(indices, (str, bytes)) or not hasattr(indices, "__iter__"):
        raise ValueError("categorical_indices must be a sequence of column positions.")
    indices = list(indices)
    if any(
        isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < X.shape[1]
        for i in indices
    ) or len(set(indices)) != len(indices):
        raise ValueError("categorical_indices must contain unique valid column indices.")
    return np.isin(np.arange(X.shape[1]), indices)


def _augment(X, ids, quota, *, categorical, k_neighbors, random_state):
    """Append synthetic rows after the original, unscaled support."""
    counts = np.bincount(ids)
    missing = np.flatnonzero(counts < quota)
    if np.min(counts[missing]) < 2:
        raise ValueError("SMOTE requires at least two real rows in each oversampled class.")

    try:
        import pandas as pd
        from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
    except ImportError as exc:
        raise ImportError("Install 'hachure-lattice[smote]' for synthetic oversampling.") from exc

    named = hasattr(X, "iloc")
    frame = X if named else pd.DataFrame(X).infer_objects()
    if frame.isna().any().any():
        raise ValueError("Impute missing values within each training fold before SMOTE.")
    if any(dtype.kind == "c" for dtype in frame.dtypes):
        raise ValueError("SMOTE does not support complex features.")
    if categorical is None:
        categorical = np.array([dtype.kind not in "iuf" for dtype in frame.dtypes])
    numeric = ~categorical
    data = np.empty(frame.shape, dtype=float)
    levels = {}
    for i in np.flatnonzero(categorical):
        data[:, i], levels[i] = pd.factorize(frame.iloc[:, i])
    if numeric.any():
        continuous = frame.iloc[:, numeric]
        values = continuous.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("SMOTE requires finite numeric features.")
        # Pandas promotes retained integers when it appends fractional rows.
        # Compare as Python scalars so a float cast cannot hide a lost bit.
        for i, dtype in enumerate(continuous.dtypes):
            if dtype.kind in "iuO" and continuous.iloc[:, i].to_numpy(dtype=object).tolist() != values[:, i].tolist():
                raise ValueError("SMOTE would lose numeric precision. Declare integer categories explicitly.")
        scaler = StandardScaler()
        data[:, numeric] = scaler.fit_transform(values)

    options = dict(
        sampling_strategy={int(k): int(quota[k]) for k in missing},
        k_neighbors=min(int(k_neighbors), int(counts[missing].min()) - 1),
        random_state=random_state,
    )
    if not categorical.any():
        sampler = SMOTE(**options)
    elif categorical.all():
        sampler = SMOTEN(**options)
    else:
        sampler = SMOTENC(categorical_features=np.flatnonzero(categorical).tolist(), **options)
    augmented, labels = sampler.fit_resample(data, ids)
    extra = augmented[len(ids):]
    if numeric.any():
        extra[:, numeric] = scaler.inverse_transform(extra[:, numeric])
    if (not np.isfinite(extra).all() or not np.array_equal(labels[:len(ids)], ids)
            or not np.array_equal(np.bincount(labels), quota)):
        raise ValueError("Invalid synthetic rows or unexpected class counts.")

    synthetic = pd.DataFrame(extra, columns=frame.columns)
    for i, values in levels.items():
        codes = extra[:, i].astype(np.intp)
        if not np.array_equal(codes, extra[:, i]) or np.any((codes < 0) | (codes >= len(values))):
            raise ValueError("SMOTE produced an invalid category.")
        synthetic[frame.columns[i]] = values.take(codes)
    result = pd.concat([frame, synthetic], ignore_index=True)
    if named:
        return result, labels
    # A shared float dtype can silently merge large integer category IDs.
    mixed = categorical.any() and numeric.any() and X.dtype.kind in "iuO"
    return result.to_numpy(dtype=object if mixed else None), labels
