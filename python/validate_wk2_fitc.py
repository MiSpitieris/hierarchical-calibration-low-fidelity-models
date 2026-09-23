"""Validate efficient FITC WK2 implementations.

The main numerical check compares the Woodbury FITC likelihood against the
same FITC covariance built densely. A second check confirms that FITC recovers
the exact dense WK2 covariance when every observation location is used as an
inducing location.
"""

from __future__ import annotations

import argparse

import numpy as np

from wk2_pymc import (
    WK2IndividualData,
    WK2InducingPoints,
    dense_fitc_logpdf_numpy,
    fitc_covariance_numpy,
    fitc_logpdf_numpy,
    make_inducing_points,
    mvn_cholesky_logpdf_numpy,
    wk2_cholesky_numpy,
    wk2_cov_delta_numpy,
    wk2_cov_nodelta_numpy,
    wk2_fitc_components_delta_numpy,
    wk2_fitc_components_nodelta_numpy,
    wk2_mean_numpy,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-pymc",
        action="store_true",
        help="Fail if the PyMC FITC model builders cannot be imported and compiled.",
    )
    args = parser.parse_args()

    data = _demo_data()
    inducing = make_inducing_points(data, mP=4, mI=5, strategy="quantile")
    params = {
        "rho": 0.8,
        "alpha": 14.0,
        "sigmaP": 2.5,
        "sigmaI": 6.0,
        "R": 1.15,
        "C": 0.95,
        "mu_wk2": 83.0,
        "rho_d": 0.35,
        "alpha_d": 5.5,
    }
    mu = wk2_mean_numpy(params["mu_wk2"], params["R"], data.nP, data.nI)

    _validate_nodelta_fitc(data, inducing, params, mu)
    _validate_delta_fitc(data, inducing, params, mu)
    _validate_exact_recovery(data, params, mu)
    _check_pymc_builders(data, inducing, args.require_pymc)

    print("FITC validation complete.")
    return 0


def _demo_data() -> WK2IndividualData:
    tP = np.linspace(0.02, 0.82, 7)
    tI = np.linspace(0.04, 0.80, 8)
    yP = np.array([90.0, 89.0, 86.5, 83.0, 80.0, 78.5, 77.0])
    yI = np.array([78.0, 75.5, 73.0, 70.0, 67.5, 65.0, 63.5, 62.0])
    return WK2IndividualData(tP=tP, tI=tI, yP=yP, yI=yI)


def _validate_nodelta_fitc(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    params: dict[str, float],
    mu: np.ndarray,
) -> None:
    K_fu, K_uu, K_ff_diag, noise_diag = wk2_fitc_components_nodelta_numpy(
        data=data,
        inducing=inducing,
        rho=params["rho"],
        alpha=params["alpha"],
        sigmaP=params["sigmaP"],
        sigmaI=params["sigmaI"],
        R=params["R"],
        C=params["C"],
    )
    efficient = fitc_logpdf_numpy(data.y, mu, K_fu, K_uu, K_ff_diag, noise_diag)
    dense = dense_fitc_logpdf_numpy(data.y, mu, K_fu, K_uu, K_ff_diag, noise_diag)
    _assert_scalar_close("nodelta efficient FITC logpdf", efficient, dense)


def _validate_delta_fitc(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    params: dict[str, float],
    mu: np.ndarray,
) -> None:
    K_fu, K_uu, K_ff_diag, noise_diag = wk2_fitc_components_delta_numpy(
        data=data,
        inducing=inducing,
        rho=params["rho"],
        alpha=params["alpha"],
        rho_d=params["rho_d"],
        alpha_d=params["alpha_d"],
        sigmaP=params["sigmaP"],
        sigmaI=params["sigmaI"],
        R=params["R"],
        C=params["C"],
    )
    efficient = fitc_logpdf_numpy(data.y, mu, K_fu, K_uu, K_ff_diag, noise_diag)
    dense = dense_fitc_logpdf_numpy(data.y, mu, K_fu, K_uu, K_ff_diag, noise_diag)
    _assert_scalar_close("delta efficient FITC logpdf", efficient, dense)


def _validate_exact_recovery(
    data: WK2IndividualData,
    params: dict[str, float],
    mu: np.ndarray,
) -> None:
    full_inducing = WK2InducingPoints(zP=data.tP, zI=data.tI)
    K_fu, K_uu, K_ff_diag, noise_diag = wk2_fitc_components_nodelta_numpy(
        data=data,
        inducing=full_inducing,
        rho=params["rho"],
        alpha=params["alpha"],
        sigmaP=params["sigmaP"],
        sigmaI=params["sigmaI"],
        R=params["R"],
        C=params["C"],
    )
    fitc_cov = fitc_covariance_numpy(
        K_fu, K_uu, K_ff_diag, noise_diag, jitter=1e-12, diag_jitter=0.0
    )
    exact_cov = wk2_cov_nodelta_numpy(
        data.tP,
        data.tI,
        params["rho"],
        params["alpha"],
        params["sigmaP"],
        params["sigmaI"],
        params["R"],
        params["C"],
    )
    _assert_array_close("nodelta full-inducing covariance", fitc_cov, exact_cov, atol=1e-9)

    fitc_logpdf = mvn_cholesky_logpdf_numpy(data.y, mu, wk2_cholesky_numpy(fitc_cov))
    exact_logpdf = mvn_cholesky_logpdf_numpy(data.y, mu, wk2_cholesky_numpy(exact_cov))
    _assert_scalar_close("nodelta full-inducing logpdf", fitc_logpdf, exact_logpdf, atol=1e-9)

    K_fu, K_uu, K_ff_diag, noise_diag = wk2_fitc_components_delta_numpy(
        data=data,
        inducing=full_inducing,
        rho=params["rho"],
        alpha=params["alpha"],
        rho_d=params["rho_d"],
        alpha_d=params["alpha_d"],
        sigmaP=params["sigmaP"],
        sigmaI=params["sigmaI"],
        R=params["R"],
        C=params["C"],
    )
    fitc_cov = fitc_covariance_numpy(
        K_fu, K_uu, K_ff_diag, noise_diag, jitter=1e-12, diag_jitter=0.0
    )
    exact_cov = wk2_cov_delta_numpy(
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
    _assert_array_close("delta full-inducing covariance", fitc_cov, exact_cov, atol=1e-9)


def _check_pymc_builders(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    require_pymc: bool,
) -> None:
    if not require_pymc:
        print("[skip] PyMC FITC model build: pass --require-pymc to compile graphs.")
        return

    try:
        from wk2_pymc.models import build_wk2_delta_fitc_model, build_wk2_nodelta_fitc_model

        for name, builder in [
            ("nodelta", build_wk2_nodelta_fitc_model),
            ("delta", build_wk2_delta_fitc_model),
        ]:
            model = builder(data, inducing)
            logp = model.compile_logp()(model.initial_point())
            if not np.isfinite(logp):
                raise AssertionError(f"{name} FITC initial logp is not finite: {logp}")
            print(f"[ok] PyMC {name} FITC model initial logp: {logp:.6f}")
    except ImportError as exc:
        raise ImportError("PyMC FITC model build was required but dependencies are missing") from exc


def _assert_scalar_close(name: str, actual: float, expected: float, atol: float = 1e-8) -> None:
    diff = abs(actual - expected)
    print(f"[ok] {name}: diff={diff:.3e}, value={actual:.6f}")
    if not np.isclose(actual, expected, rtol=1e-10, atol=atol):
        raise AssertionError(f"{name} differs by {diff}")


def _assert_array_close(
    name: str,
    actual: np.ndarray,
    expected: np.ndarray,
    atol: float = 1e-10,
) -> None:
    max_abs_diff = float(np.max(np.abs(actual - expected)))
    print(f"[ok] {name}: max_abs_diff={max_abs_diff:.3e}")
    if not np.allclose(actual, expected, rtol=1e-10, atol=atol):
        raise AssertionError(f"{name} differs by {max_abs_diff}")


if __name__ == "__main__":
    raise SystemExit(main())
