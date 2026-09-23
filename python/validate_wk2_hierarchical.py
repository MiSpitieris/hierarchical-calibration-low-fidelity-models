"""Validate PyMC construction of the WK2 hierarchical models."""

from __future__ import annotations

import numpy as np

from wk2_pymc import (
    WK2PopulationData,
    load_inflow_time,
    make_inducing_points,
    simulate_wk3_observations_from_inflow,
)
from wk2_pymc.models import (
    build_wk2_common_delta_hierarchical_fitc_model,
    build_wk2_common_delta_hierarchical_model,
    build_wk2_shared_delta_hierarchical_fitc_model,
    build_wk2_shared_delta_hierarchical_model,
)


def main() -> int:
    population = _small_realistic_population()
    inducing = [
        make_inducing_points(population.individual(subject_index), mP=3, mI=3)
        for subject_index in range(population.Ns)
    ]

    for name, builder in [
        ("common_delta", build_wk2_common_delta_hierarchical_model),
        ("shared_delta", build_wk2_shared_delta_hierarchical_model),
        (
            "common_delta_fitc",
            lambda data, jitter: build_wk2_common_delta_hierarchical_fitc_model(
                data, inducing, jitter=jitter
            ),
        ),
        (
            "shared_delta_fitc",
            lambda data, jitter: build_wk2_shared_delta_hierarchical_fitc_model(
                data, inducing, jitter=jitter
            ),
        ),
    ]:
        model = builder(population, jitter=1e-6)
        print(f"[ok] built {name}: {len(model.free_RVs)} free RVs")
        print(f"[ok] {name} observed RVs: {[rv.name for rv in model.observed_RVs]}")

        initial_point = model.initial_point()
        logp = model.compile_logp()(initial_point)
        if not np.isfinite(logp):
            raise AssertionError(f"{name} initial logp is not finite: {logp}")
        print(f"[ok] {name} initial logp: {logp:.6f}")

    print("Hierarchical validation complete.")
    return 0


def _small_realistic_population() -> WK2PopulationData:
    inflow = load_inflow_time(scale=0.95)
    subjects = [
        simulate_wk3_observations_from_inflow(
            inflow=inflow,
            R=1.0,
            C=0.95,
            Z=0.03,
            nP=4,
            nI=5,
            n_cycles=1,
            seed=101,
        ),
        simulate_wk3_observations_from_inflow(
            inflow=inflow,
            R=1.3,
            C=1.2,
            Z=0.07,
            nP=4,
            nI=5,
            n_cycles=1,
            seed=102,
        ),
    ]
    return WK2PopulationData(
        tP=np.vstack([subject.observed.tP for subject in subjects]),
        tI=np.vstack([subject.observed.tI for subject in subjects]),
        yP=np.vstack([subject.observed.yP for subject in subjects]),
        yI=np.vstack([subject.observed.yI for subject in subjects]),
    )


if __name__ == "__main__":
    raise SystemExit(main())
