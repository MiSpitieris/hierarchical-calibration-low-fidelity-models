"""Simulation helpers for the independent PI-WK2 examples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import WK2IndividualData, wk2_cov_delta_numpy, wk2_cov_nodelta_numpy, wk2_mean_numpy


@dataclass(frozen=True)
class WK2SimulationTruth:
    """True parameter values used to simulate an independent WK2 data set."""

    R: float = 1.2
    C: float = 1.0
    mu_wk2: float = 85.0
    rho: float = 0.45
    alpha: float = 16.0
    sigmaP: float = 3.0
    sigmaI: float = 6.0
    rho_d: float = 0.25
    alpha_d: float = 5.0


def default_observation_times(
    nP: int = 10,
    nI: int = 12,
    start: float = 0.0,
    stop: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return staggered pressure and inflow observation times."""

    if nP < 1 or nI < 1:
        raise ValueError("nP and nI must both be positive")
    tP = np.linspace(start, stop, nP)
    half_step = 0.5 * (stop - start) / max(nI - 1, 1)
    tI = np.linspace(start + half_step, stop - half_step, nI)
    return tP, tI


def simulate_wk2_nodelta_data(
    truth: WK2SimulationTruth = WK2SimulationTruth(),
    nP: int = 10,
    nI: int = 12,
    seed: int = 123,
    jitter: float = 1e-8,
) -> WK2IndividualData:
    """Simulate observations from the independent WK2 no-discrepancy model."""

    tP, tI = default_observation_times(nP=nP, nI=nI)
    mu = wk2_mean_numpy(truth.mu_wk2, truth.R, nP, nI)
    cov = wk2_cov_nodelta_numpy(
        tP,
        tI,
        truth.rho,
        truth.alpha,
        truth.sigmaP,
        truth.sigmaI,
        truth.R,
        truth.C,
        jitter=jitter,
    )
    y = np.random.default_rng(seed).multivariate_normal(mu, cov)
    return WK2IndividualData(tP=tP, tI=tI, yP=y[:nP], yI=y[nP:])


def simulate_wk2_delta_data(
    truth: WK2SimulationTruth = WK2SimulationTruth(),
    nP: int = 10,
    nI: int = 12,
    seed: int = 123,
    jitter: float = 1e-8,
) -> WK2IndividualData:
    """Simulate observations from the independent WK2 pressure-discrepancy model."""

    tP, tI = default_observation_times(nP=nP, nI=nI)
    mu = wk2_mean_numpy(truth.mu_wk2, truth.R, nP, nI)
    cov = wk2_cov_delta_numpy(
        tP,
        tI,
        truth.rho,
        truth.alpha,
        truth.sigmaP,
        truth.sigmaI,
        truth.rho_d,
        truth.alpha_d,
        truth.R,
        truth.C,
        jitter=jitter,
    )
    y = np.random.default_rng(seed).multivariate_normal(mu, cov)
    return WK2IndividualData(tP=tP, tI=tI, yP=y[:nP], yI=y[nP:])


def truth_as_dict(truth: WK2SimulationTruth) -> dict[str, float]:
    """Return truth values in a format convenient for posterior summaries."""

    return {
        "R": truth.R,
        "C": truth.C,
        "mu_wk2": truth.mu_wk2,
        "rho": truth.rho,
        "alpha": truth.alpha,
        "sigmaP": truth.sigmaP,
        "sigmaI": truth.sigmaI,
        "rho_d": truth.rho_d,
        "alpha_d": truth.alpha_d,
    }
