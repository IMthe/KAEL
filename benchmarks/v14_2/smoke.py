"""Exercise all five policies on a small synthetic surface without study data."""
import numpy as np
from threadpoolctl import threadpool_limits

from run_v14_2 import ROUNDS, run_one_surface_methods
from methods import METHODS


def main():
    x = np.tile(np.linspace(0, 1, 7), 5)
    nv = np.repeat(np.linspace(0, 0.4, 5), 7)
    phi = 1.72 + 0.08 * x + 0.015 * nv
    sigma = 0.4 + np.exp(-10 * (x - 0.43)**2 - 22 * (nv - 0.16)**2)
    initial = [6, 0]
    surface = dict(
        sigma_true=sigma, stacking_true=np.where(x < 0.65, "ccp", "hcp"),
        f_star=sigma.max(), f_init=sigma[initial].max(),
        top1pct_threshold=np.quantile(sigma, 0.99),
        surface_type="synthetic", replicate_id=0,
    )
    rng = np.random.default_rng(2026)
    prior_phi = rng.uniform(1.65, 1.85, 16)
    prior_nv = rng.uniform(0, 0.4, 16)
    prior_y = 0.3 + np.exp(-200 * (prior_phi - 1.75)**2 - 4 * prior_nv)
    with threadpool_limits(limits=1):
        rows, keys = run_one_surface_methods(
            "synthetic_noise0", "synthetic", "noise0", 0.0, surface,
            prior_phi, prior_nv, (prior_phi < 1.77).astype(int), prior_y,
            np.zeros(16, dtype=bool), np.zeros(16), phi, nv, x,
            np.array([phi.mean(), nv.mean()]), np.array([phi.std(), nv.std()]),
            initial, np.random.SeedSequence(12345),
        )
    assert len(keys) == len(set(keys))
    assert len(rows) == 5 * ROUNDS
    for method in METHODS:
        values = [r["normalized_simple_regret"] for r in rows if r["method"] == method]
        assert len(values) == ROUNDS and np.isfinite(values).all()
        assert np.all(np.diff(values) <= 1e-12)
    print(f"PASS | synthetic example | {len(METHODS)} methods | {ROUNDS} rounds | {len(rows)} rows")


if __name__ == "__main__":
    main()
