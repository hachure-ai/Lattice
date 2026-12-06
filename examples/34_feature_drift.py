"""Monitor unlabeled input batches with `pip install pandas`."""

import numpy as np
import pandas as pd

from lattice.data.drift import feature_drift_report


def main():
    rng = np.random.default_rng(42)
    reference = pd.DataFrame(
        {"temperature": rng.normal(20, 2, 200), "channel": rng.choice(["web", "store"], 200)}
    )
    current = pd.DataFrame(
        {"temperature": rng.normal(23, 2, 200), "channel": rng.choice(["web", "app"], 200)}
    )
    current.loc[:14, "temperature"] = np.nan

    for feature in feature_drift_report(reference, current):
        print(
            f"{feature.feature}: {feature.kind} distance={feature.distance:.3f}, "
            f"missing {feature.reference_missing_rate:.1%} -> {feature.current_missing_rate:.1%}"
        )
        if feature.unseen_category_rate is not None:
            print(f"  Unseen category rate: {feature.unseen_category_rate:.1%}")


if __name__ == "__main__":
    main()
