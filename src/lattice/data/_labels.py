"""Lossless conversion of discrete labels and group identifiers."""

import numpy as np


def label_vector(values, *, name="labels") -> np.ndarray:
    """Validate scalars before NumPy can coerce missing values or merge classes."""
    if np.ma.is_masked(values):
        raise ValueError(f"Masked {name} must not be used as observations.")
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or not raw.size:
        raise ValueError(f"Provide a nonempty vector of {name}.")
    if any(not np.isscalar(v) or v != v for v in raw):
        raise ValueError(f"Provide observed scalar {name}.")
    result = np.asarray(raw.tolist())
    if result.tolist() != raw.tolist():
        raise ValueError(f"Use consistent types for {name} without loss of precision.")
    return result
