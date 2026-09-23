"""Numerical WK2 mean/covariance functions translated from Stan.

These functions intentionally mirror:

- STAN/WK2/WK2_nodelta.stan
- STAN/WK2/WK2_delta.stan

The default covariance has no extra jitter so it can be compared directly with
the Stan definitions. Pass a small jitter when sampling if Cholesky
decomposition needs additional numerical conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WK2IndividualData:
    """Single-individual pressure/flow observations for the independent models."""

    tP: np.ndarray
    tI: np.ndarray
    yP: np.ndarray
    yI: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "tP", _as_1d_float("tP", self.tP))
        object.__setattr__(self, "tI", _as_1d_float("tI", self.tI))
        object.__setattr__(self, "yP", _as_1d_float("yP", self.yP))
        object.__setattr__(self, "yI", _as_1d_float("yI", self.yI))
        if self.tP.shape != self.yP.shape:
            raise ValueError("tP and yP must have the same length")
        if self.tI.shape != self.yI.shape:
            raise ValueError("tI and yI must have the same length")

    @property
    def nP(self) -> int:
        return int(self.tP.size)

    @property
    def nI(self) -> int:
        return int(self.tI.size)

    @property
    def y(self) -> np.ndarray:
        return np.concatenate([self.yP, self.yI])


@dataclass(frozen=True)
class WK2PopulationData:
    """Population pressure/flow observations for the hierarchical WK2 models."""

    tP: np.ndarray
    tI: np.ndarray
    yP: np.ndarray
    yI: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "tP", _as_2d_float("tP", self.tP))
        object.__setattr__(self, "tI", _as_2d_float("tI", self.tI))
        object.__setattr__(self, "yP", _as_2d_float("yP", self.yP))
        object.__setattr__(self, "yI", _as_2d_float("yI", self.yI))
        if self.tP.shape != self.yP.shape:
            raise ValueError("tP and yP must have the same shape")
        if self.tI.shape != self.yI.shape:
            raise ValueError("tI and yI must have the same shape")
        if self.tP.shape[0] != self.tI.shape[0]:
            raise ValueError("pressure and flow matrices must have the same number of subjects")

    @property
    def Ns(self) -> int:
        return int(self.tP.shape[0])

    @property
    def nP(self) -> int:
        return int(self.tP.shape[1])

    @property
    def nI(self) -> int:
        return int(self.tI.shape[1])

    @property
    def y(self) -> np.ndarray:
        return np.concatenate([self.yP, self.yI], axis=1)

    def individual(self, subject_index: int) -> WK2IndividualData:
        return WK2IndividualData(
            tP=self.tP[subject_index],
            tI=self.tI[subject_index],
            yP=self.yP[subject_index],
            yI=self.yI[subject_index],
        )


def _as_1d_float(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _as_2d_float(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def wk2_mean_numpy(mu_wk2: float, R: float, nP: int, nI: int) -> np.ndarray:
    """Mean vector from Stan's mu_fn."""

    return np.concatenate(
        [
            np.full(nP, mu_wk2, dtype=float),
            np.full(nI, mu_wk2 / R, dtype=float),
        ]
    )


def wk2_cov_nodelta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    rho: float,
    alpha: float,
    sigmaP: float,
    sigmaI: float,
    R: float,
    C: float,
    jitter: float = 0.0,
) -> np.ndarray:
    """WK2 PI covariance from WK2_nodelta.stan."""

    tP = _as_1d_float("tP", tP)
    tI = _as_1d_float("tI", tI)
    Kpp, Kpi, Kii = _wk2_base_blocks_numpy(tP, tI, rho, alpha, sigmaP, sigmaI, R, C)
    K = np.block([[Kpp, Kpi], [Kpi.T, Kii]])
    if jitter:
        K = K + float(jitter) * np.eye(K.shape[0])
    return K


def wk2_cov_delta_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    rho: float,
    alpha: float,
    sigmaP: float,
    sigmaI: float,
    rho_d: float,
    alpha_d: float,
    R: float,
    C: float,
    jitter: float = 0.0,
) -> np.ndarray:
    """WK2 PI covariance with pressure discrepancy from WK2_delta.stan."""

    tP = _as_1d_float("tP", tP)
    tI = _as_1d_float("tI", tI)
    K = wk2_cov_nodelta_numpy(tP, tI, rho, alpha, sigmaP, sigmaI, R, C)

    dt_pp = tP[:, None] - tP[None, :]
    K_delta = alpha_d**2 * np.exp(-(dt_pp**2) / rho_d**2)
    K[: tP.size, : tP.size] = K[: tP.size, : tP.size] + K_delta

    if jitter:
        K = K + float(jitter) * np.eye(K.shape[0])
    return K


def _wk2_base_blocks_numpy(
    tP: np.ndarray,
    tI: np.ndarray,
    rho: float,
    alpha: float,
    sigmaP: float,
    sigmaI: float,
    R: float,
    C: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alpha2 = alpha**2
    rho2 = rho**2
    rho4 = rho2**2
    R_inv = 1.0 / R
    R_inv2 = R_inv**2
    C2 = C**2

    dt_pp = tP[:, None] - tP[None, :]
    Kpp = alpha2 * np.exp(-(dt_pp**2) / rho2)
    Kpp[np.diag_indices_from(Kpp)] += sigmaP**2

    dt_pi = tP[:, None] - tI[None, :]
    exp_pi = np.exp(-(dt_pi**2) / rho2)
    Kpi = alpha2 * (R_inv * exp_pi + 2.0 * C * dt_pi / rho2 * exp_pi)

    dt_ii = tI[:, None] - tI[None, :]
    exp_ii = np.exp(-(dt_ii**2) / rho2)
    Kii = alpha2 * (
        R_inv2 * exp_ii
        + C2 * (2.0 / rho2 * exp_ii - 4.0 * dt_ii**2 / rho4 * exp_ii)
    )
    Kii[np.diag_indices_from(Kii)] += sigmaI**2

    return Kpp, Kpi, Kii


def wk2_cholesky_numpy(K: np.ndarray) -> np.ndarray:
    """Return the lower Cholesky factor used by Stan's multi_normal_cholesky."""

    return np.linalg.cholesky(np.asarray(K, dtype=float))


def mvn_cholesky_logpdf_numpy(y: np.ndarray, mu: np.ndarray, chol: np.ndarray) -> float:
    """Multivariate normal log-density parameterized by a Cholesky factor."""

    y = _as_1d_float("y", y)
    mu = _as_1d_float("mu", mu)
    chol = np.asarray(chol, dtype=float)
    if y.shape != mu.shape:
        raise ValueError("y and mu must have the same shape")
    if chol.shape != (y.size, y.size):
        raise ValueError("chol must be square with dimension len(y)")

    centered = y - mu
    solved = np.linalg.solve(chol, centered)
    log_det = np.sum(np.log(np.diag(chol)))
    return float(-0.5 * y.size * np.log(2.0 * np.pi) - log_det - 0.5 * solved @ solved)
