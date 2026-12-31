"""Fine-tune Lattice regression quantiles on context–query episodes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_pinball_loss
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.adapt.finetuning import finetune_regressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    base = LatticeRegressor(
        model_version="1.0", model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2, kv_cache=True,
    ).fit(X_train, y_train)
    levels = [0.1, 0.5, 0.9]
    original = base.predict(X_test, output_type=["mean", "quantiles"], alphas=levels)
    with TemporaryDirectory() as directory:
        result = finetune_regressor(
            base, X_train, y_train, output_path=Path(directory) / "diabetes.ckpt",
            steps=8, support_size=100, query_size=36,
        )
        adapted = result.regressor.predict(X_test, output_type=["mean", "quantiles"], alphas=levels)
        print(f"Completed {len(result.losses)} fine-tuning steps")
        for column, level in enumerate(levels):
            before = mean_pinball_loss(y_test, original["quantiles"][:, column], alpha=level)
            after = mean_pinball_loss(y_test, adapted["quantiles"][:, column], alpha=level)
            print(f"Pinball loss at {level:.0%}: {before:.2f} before, {after:.2f} after")
        print(f"Point MAE: {mean_absolute_error(y_test, original['mean']):.2f} before, "
              f"{mean_absolute_error(y_test, adapted['mean']):.2f} after")


if __name__ == "__main__":
    main()
