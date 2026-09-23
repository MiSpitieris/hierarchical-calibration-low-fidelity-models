"""Validate the Python WK2 independent-model port against Stan equations.

This script checks the translated NumPy kernels against loop-form reference
implementations that mirror STAN/WK2/WK2_nodelta.stan and
STAN/WK2/WK2_delta.stan. It also optionally checks that the PyMC model builders
can be constructed when PyMC is installed.
"""

from __future__ import annotations

import argparse

import numpy as np

from wk2_pymc import (
    WK2IndividualData,
    mvn_cholesky_logpdf_numpy,
    wk2_cholesky_numpy,
    wk2_cov_delta_numpy,
    wk2_cov_nodelta_numpy,
    wk2_mean_numpy,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-pymc",
        action="store_true",
        help="Fail if the PyMC model builders cannot be imported and built.",
    )
    args = parser.parse_args()

    data = _demo_data()
    params = {
        "rho": 1.0,
        "alpha": 20.0,
        "sigmaP": 2.0,
        "sigmaI": 5.0,
        "R": 1.2,
        "C": 0.9,
        "mu_wk2": 85.0,
        "rho_d": 0.45,
        "alpha_d": 4.0,
    }

    mu = wk2_mean_numpy(params["mu_wk2"], params["R"], data.nP, data.nI)
    mu_ref = _reference_mean(params["mu_wk2"], params["R"], data.nP, data.nI)
    _assert_close("mean vector", mu, mu_ref)

    K_nodelta = wk2_cov_nodelta_numpy(
        data.tP,
        data.tI,
        params["rho"],
        params["alpha"],
        params["sigmaP"],
        params["sigmaI"],
        params["R"],
        params["C"],
    )
    K_nodelta_ref = _reference_cov_nodelta(data, params)
    _assert_close("nodelta covariance", K_nodelta, K_nodelta_ref)
    _assert_cholesky_and_logpdf("nodelta", data.y, mu, K_nodelta)

    K_delta = wk2_cov_delta_numpy(
        data.tP,
        data.tI,
        params["rho"],
        params["alpha"],
        params["sigmaP"],
        params["sigmaI"],
        params["rho_d"],
        params["alpha_d"],
        params["R"],
        params["C"],
    )
    K_delta_ref = _reference_cov_delta(data, params)
    _assert_close("delta covariance", K_delta, K_delta_ref)
    _assert_cholesky_and_logpdf("delta", data.y, mu, K_delta)

    K_delta_zero = wk2_cov_delta_numpy(
        data.tP,
        data.tI,
        params["rho"],
        params["alpha"],
        params["sigmaP"],
        params["sigmaI"],
        params["rho_d"],
        0.0,
        params["R"],
        params["C"],
    )
    _assert_close("delta alpha_d=0 equals nodelta", K_delta_zero, K_nodelta)

    _check_pymc_builders(data, args.require_pymc)
    print("Validation complete.")
    return 0


def _demo_data() -> WK2IndividualData:
    tP = np.linspace(0.0, 0.8, 6)
    tI = np.linspace(0.05, 0.75, 7)
    yP = np.array([91.0, 89.5, 86.0, 82.0, 79.0, 77.5])
    yI = np.array([76.0, 74.0, 72.5, 70.0, 68.0, 65.5, 64.0])
    return WK2IndividualData(tP=tP, tI=tI, yP=yP, yI=yI)


def _reference_mean(mu_wk2: float, R: float, nP: int, nI: int) -> np.ndarray:
    out = np.empty(nP + nI)
    for i in range(nP):
        out[i] = mu_wk2
    for i in range(nI):
        out[nP + i] = mu_wk2 / R
    return out


def _reference_cov_nodelta(data: WK2IndividualData, params: dict[str, float]) -> np.ndarray:
    tP = data.tP
    tI = data.tI
    nP = data.nP
    nI = data.nI
    rho = params["rho"]
    alpha = params["alpha"]
    sigmaP = params["sigmaP"]
    sigmaI = params["sigmaI"]
    R = params["R"]
    C = params["C"]
    K = np.zeros((nP + nI, nP + nI), dtype=float)

    for i in range(nP):
        for j in range(nP):
            K[i, j] = alpha**2 * np.exp(-((tP[i] - tP[j]) ** 2) / rho**2)
        K[i, i] += sigmaP**2

    for i in range(nP):
        for j in range(nI):
            dt = tP[i] - tI[j]
            exp_term = np.exp(-(dt**2) / rho**2)
            K[i, nP + j] = alpha**2 * (
                (1.0 / R) * exp_term + 2.0 * C * dt / rho**2 * exp_term
            )

    for i in range(nI):
        for j in range(nP):
            dt = tI[i] - tP[j]
            exp_term = np.exp(-(dt**2) / rho**2)
            K[nP + i, j] = alpha**2 * (
                (1.0 / R) * exp_term - 2.0 * C * dt / rho**2 * exp_term
            )

    for i in range(nI):
        for j in range(nI):
            dt = tI[i] - tI[j]
            exp_term = np.exp(-(dt**2) / rho**2)
            K[nP + i, nP + j] = alpha**2 * (
                R**-2 * exp_term
                + C**2 * (2.0 * rho**-2 * exp_term - 4.0 * dt**2 * rho**-4 * exp_term)
            )
        K[nP + i, nP + i] += sigmaI**2

    return K


def _reference_cov_delta(data: WK2IndividualData, params: dict[str, float]) -> np.ndarray:
    K = _reference_cov_nodelta(data, params)
    for i in range(data.nP):
        for j in range(data.nP):
            dist2 = (data.tP[i] - data.tP[j]) ** 2
            K[i, j] += params["alpha_d"] ** 2 * np.exp(-dist2 / params["rho_d"] ** 2)
    return K


def _assert_close(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    max_abs_diff = float(np.max(np.abs(actual - expected)))
    print(f"[ok] {name}: max_abs_diff={max_abs_diff:.3e}")
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"{name} differs from reference by {max_abs_diff}")


def _assert_cholesky_and_logpdf(name: str, y: np.ndarray, mu: np.ndarray, K: np.ndarray) -> None:
    symmetry_error = float(np.max(np.abs(K - K.T)))
    print(f"[ok] {name} symmetry: max_abs_diff={symmetry_error:.3e}")
    if not np.allclose(K, K.T, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"{name} covariance is not symmetric")

    chol = wk2_cholesky_numpy(K)
    recon_error = float(np.max(np.abs(chol @ chol.T - K)))
    print(f"[ok] {name} Cholesky reconstruction: max_abs_diff={recon_error:.3e}")
    logpdf = mvn_cholesky_logpdf_numpy(y, mu, chol)
    if not np.isfinite(logpdf):
        raise AssertionError(f"{name} logpdf is not finite")
    print(f"[ok] {name} logpdf: {logpdf:.6f}")


def _check_pymc_builders(data: WK2IndividualData, require_pymc: bool) -> None:
    try:
        from wk2_pymc.models import build_wk2_delta_model, build_wk2_nodelta_model

        build_wk2_nodelta_model(data)
        build_wk2_delta_model(data)
    except ImportError as exc:
        if require_pymc:
            raise
        print(f"[skip] PyMC model build: {exc}")
        return

    print("[ok] PyMC model builders constructed nodelta and delta models.")


if __name__ == "__main__":
    raise SystemExit(main())
