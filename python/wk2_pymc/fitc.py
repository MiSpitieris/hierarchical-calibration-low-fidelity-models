"""Efficient FITC helpers for the independent WK2 PI-prior models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import (
    WK2IndividualData,
    mvn_cholesky_logpdf_numpy,
    wk2_cholesky_numpy,
    wk2_cov_delta_numpy,
    wk2_cov_nodelta_numpy,
)


@dataclass(frozen=True)
class WK2InducingPoints:
    """Pressure and inflow inducing locations for sparse WK2 models."""

    zP: np.ndarray
    zI: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "zP", _as_1d_float("zP", self.zP))
        object.__setattr__(self, "zI", _as_1d_float("zI", self.zI))

    @property
    def mP(self) -> int:
        return int(self.zP.size)

    @property
    def mI(self) -> int:
        return int(self.zI.size)


def make_inducing_points(
    data: WK2IndividualData,
    mP: int,
    mI: int,
    strategy: str = "quantile",
) -> WK2InducingPoints:
    """Create fixed inducing locations from observation times.

    The original Section 7 R notebooks optimize these locations first and then
    sample with them fixed. This helper gives a deterministic starting point for
    validation and notebooks; optimized locations can still be passed directly.
    """

    if mP < 1 or mI < 1:
        raise ValueError("mP and mI must both be positive")
    if strategy == "quantile":
        zP = _interior_quantiles(data.tP, mP)
        zI = _interior_quantiles(data.tI, mI)
    elif strategy == "even":
        zP = _interior_even_grid(data.tP, mP)
        zI = _interior_even_grid(data.tI, mI)
    else:
        raise ValueError("strategy must be 'quantile' or 'even'")
    return WK2InducingPoints(zP=zP, zI=zI)


def wk2_latent_diag_nodelta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    rho: float,
    alpha: float,
    R: float,
    C: float,
) -> np.ndarray:
    """Diagonal of the noise-free WK2 PI-prior covariance."""

    tP = _as_1d_float("tP", tP)
    tI = _as_1d_float("tI", tI)
    alpha2 = alpha**2
    flow_diag = alpha2 * (R**-2 + C**2 * 2.0 / rho**2)
    return np.concatenate(
        [
            np.full(tP.size, alpha2, dtype=float),
            np.full(tI.size, flow_diag, dtype=float),
        ]
    )


def wk2_latent_diag_delta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    rho: float,
    alpha: float,
    rho_d: float,
    alpha_d: float,
    R: float,
    C: float,
    delta_multiplier: float = 1.0,
) -> np.ndarray:
    """Diagonal of the noise-free WK2 PI-prior covariance with discrepancy."""

    diag = wk2_latent_diag_nodelta_numpy(tP, tI, rho, alpha, R, C)
    diag[: np.asarray(tP).size] += float(delta_multiplier) * alpha_d**2
    return diag


def wk2_cross_cov_nodelta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    zP: np.ndarray,
    zI: np.ndarray,
    rho: float,
    alpha: float,
    R: float,
    C: float,
) -> np.ndarray:
    """Noise-free cross-covariance K(X, Z) for the WK2 PI prior."""

    tP = _as_1d_float("tP", tP)
    tI = _as_1d_float("tI", tI)
    zP = _as_1d_float("zP", zP)
    zI = _as_1d_float("zI", zI)

    Kpp = _k_pp(tP, zP, rho, alpha)
    Kpi = _k_pi(tP, zI, rho, alpha, R, C)
    Kip = _k_ip(tI, zP, rho, alpha, R, C)
    Kii = _k_ii(tI, zI, rho, alpha, R, C)
    return np.block([[Kpp, Kpi], [Kip, Kii]])


def wk2_cross_cov_delta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    zP: np.ndarray,
    zI: np.ndarray,
    rho: float,
    alpha: float,
    rho_d: float,
    alpha_d: float,
    R: float,
    C: float,
    delta_multiplier: float = 1.0,
) -> np.ndarray:
    """Noise-free K(X, Z) for the WK2 PI prior with pressure discrepancy."""

    K = wk2_cross_cov_nodelta_numpy(tP, tI, zP, zI, rho, alpha, R, C)
    nP = np.asarray(tP).size
    mP = np.asarray(zP).size
    dt = np.asarray(tP, dtype=float)[:, None] - np.asarray(zP, dtype=float)[None, :]
    K[:nP, :mP] += float(delta_multiplier) * alpha_d**2 * np.exp(-(dt**2) / rho_d**2)
    return K


def fitc_logpdf_numpy(
    y: np.ndarray,
    mu: np.ndarray,
    K_fu: np.ndarray,
    K_uu: np.ndarray,
    K_ff_diag: np.ndarray,
    noise_diag: np.ndarray,
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
    stan_cholesky_logdet: bool = False,
) -> float:
    """FITC multivariate-normal log density using Woodbury algebra.

    This evaluates N(mu, Q_ff + diag(K_ff - diag(Q_ff)) + Sigma) without
    constructing the dense N x N covariance matrix. Set
    `stan_cholesky_logdet=True` only when reproducing the Section 7 Stan files'
    half-sized Cholesky determinant term exactly.
    """

    y = _as_1d_float("y", y)
    mu = _as_1d_float("mu", mu)
    K_fu = np.asarray(K_fu, dtype=float)
    K_uu = np.asarray(K_uu, dtype=float)
    K_ff_diag = _as_1d_float("K_ff_diag", K_ff_diag)
    noise_diag = _as_1d_float("noise_diag", noise_diag)
    if y.shape != mu.shape or y.shape != K_ff_diag.shape or y.shape != noise_diag.shape:
        raise ValueError("y, mu, K_ff_diag, and noise_diag must have the same length")
    if K_fu.shape[0] != y.size:
        raise ValueError("K_fu must have len(y) rows")
    if K_uu.shape != (K_fu.shape[1], K_fu.shape[1]):
        raise ValueError("K_uu must be square with dimension K_fu.shape[1]")

    m = K_uu.shape[0]
    K_uu_jittered = K_uu + float(jitter) * np.eye(m)
    L_uu = np.linalg.cholesky(K_uu_jittered)
    A = np.linalg.solve(L_uu, K_fu.T)
    q_diag = np.sum(A * A, axis=0)
    lambda_diag = K_ff_diag - q_diag + noise_diag + float(diag_jitter)
    if np.any(lambda_diag <= 0.0):
        return float("-inf")

    lambda_inv = 1.0 / lambda_diag
    B = np.eye(m) + (A * lambda_inv[None, :]) @ A.T
    L_b = np.linalg.cholesky(B + float(jitter) * np.eye(m))

    r = y - mu
    r_l = lambda_inv * r
    c = np.linalg.solve(L_b, A @ r_l)
    log_pi = -0.5 * y.size * np.log(2.0 * np.pi)
    log_det_lambda = -0.5 * np.sum(np.log(lambda_diag))
    log_det_b = -np.sum(np.log(np.diag(L_b)))
    if stan_cholesky_logdet:
        log_det_b *= 0.5
    quad = -0.5 * (np.dot(r, r_l) - np.dot(c, c))
    return float(log_pi + log_det_lambda + log_det_b + quad)


def fitc_covariance_numpy(
    K_fu: np.ndarray,
    K_uu: np.ndarray,
    K_ff_diag: np.ndarray,
    noise_diag: np.ndarray,
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
) -> np.ndarray:
    """Construct the dense FITC covariance, for validation only."""

    K_fu = np.asarray(K_fu, dtype=float)
    K_uu = np.asarray(K_uu, dtype=float)
    K_ff_diag = _as_1d_float("K_ff_diag", K_ff_diag)
    noise_diag = _as_1d_float("noise_diag", noise_diag)
    L_uu = np.linalg.cholesky(K_uu + float(jitter) * np.eye(K_uu.shape[0]))
    A = np.linalg.solve(L_uu, K_fu.T)
    q_ff = A.T @ A
    lambda_diag = K_ff_diag - np.diag(q_ff) + noise_diag + float(diag_jitter)
    return q_ff + np.diag(lambda_diag)


def dense_fitc_logpdf_numpy(
    y: np.ndarray,
    mu: np.ndarray,
    K_fu: np.ndarray,
    K_uu: np.ndarray,
    K_ff_diag: np.ndarray,
    noise_diag: np.ndarray,
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
) -> float:
    """Dense FITC log density used to validate the efficient implementation."""

    cov = fitc_covariance_numpy(
        K_fu=K_fu,
        K_uu=K_uu,
        K_ff_diag=K_ff_diag,
        noise_diag=noise_diag,
        jitter=jitter,
        diag_jitter=diag_jitter,
    )
    return mvn_cholesky_logpdf_numpy(y, mu, wk2_cholesky_numpy(cov))


def wk2_fitc_components_nodelta_numpy(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    rho: float,
    alpha: float,
    sigmaP: float,
    sigmaI: float,
    R: float,
    C: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return K_fu, K_uu, diag(K_ff), and observation noise for WK2 FITC."""

    K_fu = wk2_cross_cov_nodelta_numpy(
        data.tP, data.tI, inducing.zP, inducing.zI, rho, alpha, R, C
    )
    K_uu = wk2_cov_nodelta_numpy(
        inducing.zP,
        inducing.zI,
        rho,
        alpha,
        0.0,
        0.0,
        R,
        C,
    )
    K_ff_diag = wk2_latent_diag_nodelta_numpy(data.tP, data.tI, rho, alpha, R, C)
    noise_diag = np.concatenate(
        [
            np.full(data.nP, sigmaP**2, dtype=float),
            np.full(data.nI, sigmaI**2, dtype=float),
        ]
    )
    return K_fu, K_uu, K_ff_diag, noise_diag


def wk2_fitc_components_delta_numpy(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    rho: float,
    alpha: float,
    rho_d: float,
    alpha_d: float,
    sigmaP: float,
    sigmaI: float,
    R: float,
    C: float,
    delta_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return K_fu, K_uu, diag(K_ff), and observation noise for delta FITC."""

    K_fu = wk2_cross_cov_delta_numpy(
        data.tP,
        data.tI,
        inducing.zP,
        inducing.zI,
        rho,
        alpha,
        rho_d,
        alpha_d,
        R,
        C,
        delta_multiplier=delta_multiplier,
    )
    K_uu = wk2_cov_delta_numpy(
        inducing.zP,
        inducing.zI,
        rho,
        alpha,
        0.0,
        0.0,
        rho_d,
        alpha_d * np.sqrt(float(delta_multiplier)),
        R,
        C,
    )
    K_ff_diag = wk2_latent_diag_delta_numpy(
        data.tP,
        data.tI,
        rho,
        alpha,
        rho_d,
        alpha_d,
        R,
        C,
        delta_multiplier=delta_multiplier,
    )
    noise_diag = np.concatenate(
        [
            np.full(data.nP, sigmaP**2, dtype=float),
            np.full(data.nI, sigmaI**2, dtype=float),
        ]
    )
    return K_fu, K_uu, K_ff_diag, noise_diag


def _k_pp(x: np.ndarray, z: np.ndarray, rho: float, alpha: float) -> np.ndarray:
    dt = x[:, None] - z[None, :]
    return alpha**2 * np.exp(-(dt**2) / rho**2)


def _k_pi(
    tP: np.ndarray,
    zI: np.ndarray,
    rho: float,
    alpha: float,
    R: float,
    C: float,
) -> np.ndarray:
    dt = tP[:, None] - zI[None, :]
    exp_term = np.exp(-(dt**2) / rho**2)
    return alpha**2 * ((1.0 / R) * exp_term + 2.0 * C * dt / rho**2 * exp_term)


def _k_ip(
    tI: np.ndarray,
    zP: np.ndarray,
    rho: float,
    alpha: float,
    R: float,
    C: float,
) -> np.ndarray:
    dt = tI[:, None] - zP[None, :]
    exp_term = np.exp(-(dt**2) / rho**2)
    return alpha**2 * ((1.0 / R) * exp_term - 2.0 * C * dt / rho**2 * exp_term)


def _k_ii(
    tI: np.ndarray,
    zI: np.ndarray,
    rho: float,
    alpha: float,
    R: float,
    C: float,
) -> np.ndarray:
    dt = tI[:, None] - zI[None, :]
    exp_term = np.exp(-(dt**2) / rho**2)
    return alpha**2 * (
        R**-2 * exp_term + C**2 * (2.0 / rho**2 * exp_term - 4.0 * dt**2 / rho**4 * exp_term)
    )


def _interior_quantiles(values: np.ndarray, size: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, size + 2)[1:-1]
    return np.quantile(_as_1d_float("values", values), qs)


def _interior_even_grid(values: np.ndarray, size: int) -> np.ndarray:
    arr = _as_1d_float("values", values)
    return np.linspace(float(np.min(arr)), float(np.max(arr)), size + 2)[1:-1]


def _as_1d_float(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr
