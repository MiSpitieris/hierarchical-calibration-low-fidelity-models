"""Validate that wk2_pymc_claude is log-density-equivalent to wk2_pymc.

The efficiency-tuned port changes only the computational graph (set_subtensor
delta blocks, a batched hierarchical likelihood) and the recommended sampler.
The posterior must be identical, so this script builds matching models from
both packages and checks that their log densities agree at several points in
the shared parameter space.

Run from the python/ directory (or anywhere on the path):

    python3 validate_wk2_claude.py
"""

from __future__ import annotations

import sys

import numpy as np


def _build_population(seed: int = 0, Ns: int = 3, nP: int = 8, nI: int = 10):
    """Small synthetic rectangular population (no .rds / PyMC needed to build)."""

    rng = np.random.default_rng(seed)
    tP = np.sort(rng.uniform(0.0, 0.8, size=(Ns, nP)), axis=1)
    tI = np.sort(rng.uniform(0.0, 0.8, size=(Ns, nI)), axis=1)
    yP = 80.0 + rng.normal(0.0, 4.0, size=(Ns, nP))
    yI = rng.normal(0.0, 10.0, size=(Ns, nI))
    return tP, tI, yP, yI


def _compare(old_model, new_model, label: str, n_points: int = 5, tol: float = 1e-6) -> bool:
    """Compare total log densities of two models over a shared point set.

    Both models have identical free random variables, so a single transformed
    point dict feeds both. Only the likelihood graph differs.
    """

    import pymc as pm  # noqa: F401  (ensures PyMC import errors surface here)

    old_logp = old_model.compile_logp()
    new_logp = new_model.compile_logp()

    ip = old_model.initial_point()
    rng = np.random.default_rng(12345)

    worst = 0.0
    for k in range(n_points):
        point = {
            name: np.asarray(value, dtype=float)
            + (0.0 if k == 0 else rng.normal(0.0, 0.25, size=np.asarray(value).shape))
            for name, value in ip.items()
        }
        lo = float(old_logp(point))
        ln = float(new_logp(point))
        diff = abs(lo - ln)
        rel = diff / max(1.0, abs(lo))
        worst = max(worst, rel)
        flag = "ok" if rel <= tol else "FAIL"
        print(f"  [{label}] point {k}: old={lo:+.6f}  new={ln:+.6f}  rel_diff={rel:.2e}  {flag}")

    passed = worst <= tol
    print(f"  [{label}] worst relative diff = {worst:.2e} -> {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    try:
        from wk2_pymc import WK2PopulationData
        from wk2_pymc import models as old_models
        import wk2_pymc_claude
        from wk2_pymc_claude import models as new_models
    except ImportError as exc:  # pragma: no cover
        print(f"Could not import packages (need pymc installed): {exc}")
        return 2

    tP, tI, yP, yI = _build_population()
    old_data = WK2PopulationData(tP=tP, tI=tI, yP=yP, yI=yI)
    new_data = wk2_pymc_claude.WK2PopulationData(tP=tP, tI=tI, yP=yP, yI=yI)

    cases = [
        (
            "common_delta",
            old_models.build_wk2_common_delta_hierarchical_model(old_data, jitter=1e-6),
            new_models.build_wk2_common_delta_hierarchical_model(new_data, jitter=1e-6),
        ),
        (
            "shared_delta (mirror double-delta)",
            old_models.build_wk2_shared_delta_hierarchical_model(old_data, jitter=1e-6),
            new_models.build_wk2_shared_delta_hierarchical_model(new_data, jitter=1e-6),
        ),
        (
            "shared_delta (single delta)",
            old_models.build_wk2_shared_delta_hierarchical_model(
                old_data, jitter=1e-6, mirror_stan_double_delta=False
            ),
            new_models.build_wk2_shared_delta_hierarchical_model(
                new_data, jitter=1e-6, mirror_stan_double_delta=False
            ),
        ),
    ]

    all_ok = True
    for label, old_model, new_model in cases:
        all_ok &= _compare(old_model, new_model, label)

    print()
    print("Detected NUTS backends (fastest first):", wk2_pymc_claude.available_backends())
    print("Auto-resolved backend:", wk2_pymc_claude.resolve_backend())

    print()
    print("RESULT:", "ALL EQUIVALENT" if all_ok else "MISMATCH DETECTED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
