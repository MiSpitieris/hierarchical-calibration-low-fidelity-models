"""Validate wk2_pymc_claude exact-fast builders against reference builders."""

from __future__ import annotations

import numpy as np

from wk2_pymc_claude import WK2IndividualData, WK2PopulationData, simulate_wk2_delta_data
from wk2_pymc_claude.models import (
    build_wk2_common_delta_hierarchical_exact_fast_model,
    build_wk2_common_delta_hierarchical_model,
    build_wk2_delta_exact_fast_model,
    build_wk2_delta_model,
    build_wk2_nodelta_exact_fast_model,
    build_wk2_nodelta_model,
    build_wk2_shared_delta_hierarchical_exact_fast_model,
    build_wk2_shared_delta_hierarchical_model,
)


def main() -> int:
    data = _demo_individual()
    _compare_model_logp(
        "claude independent nodelta",
        build_wk2_nodelta_model(data, jitter=1e-6),
        build_wk2_nodelta_exact_fast_model(data, jitter=1e-6),
    )
    _compare_model_logp(
        "claude independent delta",
        build_wk2_delta_model(data, jitter=1e-6),
        build_wk2_delta_exact_fast_model(data, jitter=1e-6),
    )

    population = _demo_population()
    _compare_model_logp(
        "claude hierarchical common-delta",
        build_wk2_common_delta_hierarchical_model(population, jitter=1e-6),
        build_wk2_common_delta_hierarchical_exact_fast_model(population, jitter=1e-6),
    )
    _compare_model_logp(
        "claude hierarchical shared-delta",
        build_wk2_shared_delta_hierarchical_model(population, jitter=1e-6),
        build_wk2_shared_delta_hierarchical_exact_fast_model(population, jitter=1e-6),
    )

    print("wk2_pymc_claude exact-fast validation complete.")
    return 0


def _demo_individual() -> WK2IndividualData:
    return simulate_wk2_delta_data(nP=5, nI=6, seed=321)


def _demo_population() -> WK2PopulationData:
    subjects = [
        simulate_wk2_delta_data(nP=4, nI=5, seed=401),
        simulate_wk2_delta_data(nP=4, nI=5, seed=402),
    ]
    return WK2PopulationData(
        tP=np.vstack([subject.tP for subject in subjects]),
        tI=np.vstack([subject.tI for subject in subjects]),
        yP=np.vstack([subject.yP for subject in subjects]),
        yI=np.vstack([subject.yI for subject in subjects]),
    )


def _compare_model_logp(name: str, reference_model, fast_model, atol: float = 1e-6) -> None:
    point = fast_model.initial_point()
    reference_point = _subset_point(point, reference_model.initial_point())
    fast_point = _subset_point(point, fast_model.initial_point())

    reference_logp = reference_model.compile_logp()(reference_point)
    fast_logp = fast_model.compile_logp()(fast_point)
    diff = abs(float(reference_logp) - float(fast_logp))
    print(
        f"[ok] {name}: reference={reference_logp:.6f}, "
        f"exact_fast={fast_logp:.6f}, diff={diff:.3e}"
    )
    if not np.isfinite(reference_logp) or not np.isfinite(fast_logp):
        raise AssertionError(f"{name} produced a non-finite logp")
    if not np.isclose(reference_logp, fast_logp, rtol=1e-9, atol=atol):
        raise AssertionError(f"{name} exact-fast logp differs by {diff}")


def _subset_point(
    source: dict[str, np.ndarray],
    template: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {key: source[key] for key in template}


if __name__ == "__main__":
    raise SystemExit(main())
