"""Fine-tune a classifier head and load the result through normal inference."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.adapt.finetuning import finetune_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    model = LatticeClassifier(
        model_version="1.0", model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2, kv_cache=True,
    ).fit(X_train, y_train)
    before = log_loss(y_test, model.predict_proba(X_test))
    with TemporaryDirectory() as directory:
        adapted = finetune_classifier(
            model, X_train, y_train, output_path=Path(directory) / "wine.ckpt",
            steps=8, query_size=24, support_size=60,
        )
        after = log_loss(y_test, adapted.classifier.predict_proba(X_test))
        print(f"Completed {len(adapted.losses)} fine-tuning steps")
        print(f"Held-out log loss: {before:.3f} before, {after:.3f} after")


if __name__ == "__main__":
    main()
