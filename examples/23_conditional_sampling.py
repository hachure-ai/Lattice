"""Generate numeric rows and sample responses for specified feature values."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.sampling import ConditionalTabularSampler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(41)
    driver = rng.uniform(-2, 2, 120)
    response = 2.1 * driver + rng.normal(0, 0.35, len(driver))
    regressor = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    sampler = ConditionalTabularSampler(regressor).fit(np.column_stack((driver, response)))
    synthetic = sampler.generate(48, random_state=42)
    conditioned = sampler.generate(3, prefix=[[-1.5], [0.0], [1.5]], random_state=42)
    print(f"Generated {len(synthetic)} rows, feature correlation {np.corrcoef(synthetic.T)[0, 1]:.3f}")
    print("Conditional samples [fixed driver, generated response]")
    print(conditioned)


if __name__ == "__main__":
    main()
