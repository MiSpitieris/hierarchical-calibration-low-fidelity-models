"""Benchmark reference vs exact-fast independent WK2 PyMC builders.

This is an exact dense-GP benchmark. It measures graph construction, logp
compilation/evaluation, and gradient compilation/evaluation; it does not use
FITC or any other approximation.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from wk2_pymc_claude import (
    WK2IndividualData,
    build_wk2_delta_exact_fast_model,
    build_wk2_delta_model,
    build_wk2_nodelta_exact_fast_model,
    build_wk2_nodelta_model,
    load_inflow_time,
    simulate_wk2_delta_data,
    simulate_wk3_observations_from_inflow,
)


@dataclass(frozen=True)
class TimedModel:
    model: object
    build_s: float


@dataclass(frozen=True)
class Profile:
    build_s: float
    compile_logp_s: float
    logp_ms: float
    logp_value: float
    compile_dlogp_s: float | None
    dlogp_ms: float | None


def main() -> int:
    args = _parse_args()
    data, data_label = _load_data(args)
    print(
        f"Data: {data_label} "
        f"(nP={data.nP}, nI={data.nI}, total={data.nP + data.nI})"
    )
    _print_pytensor_backend()
    print(f"Repeated evaluations per compiled function: {args.n_eval}")
    print()

    cases = [
        (
            "nodelta",
            build_wk2_nodelta_model,
            build_wk2_nodelta_exact_fast_model,
        ),
        (
            "delta",
            build_wk2_delta_model,
            build_wk2_delta_exact_fast_model,
        ),
    ]

    for case_name, reference_builder, fast_builder in cases:
        print(f"{case_name}:")
        reference = _build_model(reference_builder, data)
        exact_fast = _build_model(fast_builder, data)
        reference_profile = _profile_model(reference, args.n_eval, include_grad=not args.no_grad)
        fast_profile = _profile_model(exact_fast, args.n_eval, include_grad=not args.no_grad)
        diff = abs(reference_profile.logp_value - fast_profile.logp_value)

        _print_profile("reference", reference_profile)
        _print_profile("exact_fast", fast_profile)
        print(f"  logp_abs_diff     {diff:.3e}")
        print()

    return 0


def _print_pytensor_backend() -> None:
    try:
        from pytensor import config
    except Exception as exc:
        print(f"PyTensor backend: unavailable ({exc})")
        return

    print(f"PyTensor BLAS ldflags: {config.blas__ldflags or '<empty>'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nP", type=int, default=12, help="pressure observations per cycle")
    parser.add_argument("--nI", type=int, default=14, help="flow observations per cycle")
    parser.add_argument("--n-cycles", type=int, default=2, help="number of repeated cycles")
    parser.add_argument("--n-eval", type=int, default=20, help="compiled-function evaluations")
    parser.add_argument("--seed", type=int, default=123, help="simulation seed")
    parser.add_argument(
        "--no-grad",
        action="store_true",
        help="skip compile_dlogp/evaluation timing",
    )
    return parser.parse_args()


def _load_data(args: argparse.Namespace) -> tuple[WK2IndividualData, str]:
    try:
        inflow = load_inflow_time(scale=0.95)
        simulation = simulate_wk3_observations_from_inflow(
            inflow=inflow,
            nP=args.nP,
            nI=args.nI,
            n_cycles=args.n_cycles,
            seed=args.seed,
        )
        return simulation.observed, "repository blood-flow WK3 simulation"
    except Exception as exc:
        print(f"Could not load repository blood-flow data ({exc}); using synthetic WK2 data.")
        return (
            simulate_wk2_delta_data(
                nP=args.nP * args.n_cycles,
                nI=args.nI * args.n_cycles,
                seed=args.seed,
            ),
            "synthetic WK2 fallback",
        )


def _build_model(
    builder: Callable[[WK2IndividualData], object],
    data: WK2IndividualData,
) -> TimedModel:
    start = time.perf_counter()
    model = builder(data, jitter=1e-6)
    return TimedModel(model=model, build_s=time.perf_counter() - start)


def _profile_model(timed: TimedModel, n_eval: int, include_grad: bool) -> Profile:
    point = timed.model.initial_point()

    start = time.perf_counter()
    logp_fn = timed.model.compile_logp()
    compile_logp_s = time.perf_counter() - start
    logp_value, logp_ms = _time_point_function(logp_fn, point, n_eval)

    compile_dlogp_s = None
    dlogp_ms = None
    if include_grad:
        start = time.perf_counter()
        dlogp_fn = timed.model.compile_dlogp()
        compile_dlogp_s = time.perf_counter() - start
        _, dlogp_ms = _time_point_function(dlogp_fn, point, n_eval)

    return Profile(
        build_s=timed.build_s,
        compile_logp_s=compile_logp_s,
        logp_ms=logp_ms,
        logp_value=float(logp_value),
        compile_dlogp_s=compile_dlogp_s,
        dlogp_ms=dlogp_ms,
    )


def _time_point_function(fn: Callable[[dict[str, np.ndarray]], object], point, n_eval: int):
    value = fn(point)
    start = time.perf_counter()
    for _ in range(n_eval):
        value = fn(point)
    elapsed = time.perf_counter() - start
    return value, 1000.0 * elapsed / max(n_eval, 1)


def _print_profile(label: str, profile: Profile) -> None:
    print(f"  {label:10s} build_s          {profile.build_s:9.4f}")
    print(f"  {label:10s} compile_logp_s   {profile.compile_logp_s:9.4f}")
    print(f"  {label:10s} logp_eval_ms     {profile.logp_ms:9.3f}")
    print(f"  {label:10s} logp_value       {profile.logp_value:9.3f}")
    if profile.compile_dlogp_s is None or profile.dlogp_ms is None:
        print(f"  {label:10s} compile_dlogp_s  {'skipped':>9s}")
        print(f"  {label:10s} dlogp_eval_ms    {'skipped':>9s}")
    else:
        print(f"  {label:10s} compile_dlogp_s  {profile.compile_dlogp_s:9.4f}")
        print(f"  {label:10s} dlogp_eval_ms    {profile.dlogp_ms:9.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
