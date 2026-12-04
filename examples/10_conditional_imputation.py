"""Fill numeric and categorical gaps using separate fitted Lattice models.

    python examples/10_conditional_imputation.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes

from lattice import LatticeClassifier, LatticeRegressor
from lattice.impute import LatticeImputer


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reg-model-path", type=Path, help="Local regression checkpoint.")
    parser.add_argument("--cls-model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    frame = load_diabetes(as_frame=True).data.iloc[:160].copy()
    frame["age_group"] = np.where(frame["age"] < 0, "lower", "higher")
    observed = frame.iloc[:120]
    incomplete = frame.iloc[120:].copy()
    incomplete.iloc[:6, incomplete.columns.get_loc("bmi")] = np.nan
    incomplete.iloc[3:7, incomplete.columns.get_loc("age_group")] = None

    config = dict(model_size="tiny", n_estimators=2, device="cpu", n_jobs=2, kv_cache=True)
    imputer = LatticeImputer(
        columns=["bmi", "age_group"],
        regressor=LatticeRegressor(model_path=args.reg_model_path, **config),
        classifier=LatticeClassifier(model_path=args.cls_model_path, **config),
    ).fit(observed)
    filled = imputer.transform(incomplete)
    for column in imputer.columns_:
        n_filled = incomplete[column].isna().sum() - filled[column].isna().sum()
        print(f"{column}: filled {n_filled} values")


if __name__ == "__main__":
    main()
