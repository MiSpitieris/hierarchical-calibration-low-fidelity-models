"""Generative core for amortized WK2 inference (numpy only).

Defines the per-subject parameter prior, the simulator that turns parameters
into a fixed-length observation vector ``x = [yP, yI]`` on shared known times,
and the closed-form recovery of the marginalized mean level ``mu_wk2`` (the
conjugacy hybrid from CONJUGACY.md).

The inferred ("hard") block is the part with no closed-form conditional:

    nodelta:  theta = [R, C, rho, alpha, sigmaP, sigmaI]
    delta:    theta = [R, C, rho, alpha, sigmaP, sigmaI, rho_d, alpha_d]

``mu_wk2`` is a nuisance: drawn from a broad Normal when simulating (so NPE
marginalizes it automatically) and recovered analytically per posterior draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..kernels import wk2_cov_delta_numpy, wk2_cov_nodelta_numpy, wk2_mean_numpy
from ..simulation import default_observation_times

# Default independent uniform priors for the hard block, by parameter name.
# Chosen to cover the WK3/WK2 regime in the notebooks with margin.
_DEFAULT_BOUNDS = {
    "R": (0.5, 3.0),
    "C": (0.5, 3.0),
    "rho": (0.05, 1.0),
    "alpha": (5.0, 60.0),
    "sigmaP": (0.5, 15.0),
    "sigmaI": (2.0, 25.0),
    "rho_d": (0.05, 1.0),
    "alpha_d": (0.0, 40.0),
}
_NODELTA_PARAMS = ["R", "C", "rho", "alpha", "sigmaP", "sigmaI"]
_DELTA_PARAMS = _NODELTA_PARAMS + ["rho_d", "alpha_d"]


@dataclass(frozen=True)
class AmortizedWK2Spec:
    """Prior + fixed observation design for amortized WK2 inference."""

    kind: str = "nodelta"  # "nodelta" or "delta"
    tP: np.ndarray = None  # shared pressure times, shape (nP,)
    tI: np.ndarray = None  # shared inflow times, shape (nI,)
    mu_wk2_mean: float = 90.0
    mu_wk2_sd: float = 25.0
    jitter: float = 1e-8
    param_names: tuple = field(default=())
    low: np.ndarray = field(default=None)
    high: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        if self.kind not in ("nodelta", "delta"):
            raise ValueError("kind must be 'nodelta' or 'delta'")
        names = tuple(_DELTA_PARAMS if self.kind == "delta" else _NODELTA_PARAMS)
        object.__setattr__(self, "param_names", names)
        object.__setattr__(self, "low", np.array([_DEFAULT_BOUNDS[n][0] for n in names], dtype=float))
        object.__setattr__(self, "high", np.array([_DEFAULT_BOUNDS[n][1] for n in names], dtype=float))
        if self.tP is None or self.tI is None:
            tP, tI = default_observation_times(nP=24, nI=28)
            object.__setattr__(self, "tP", np.asarray(tP, dtype=float))
            object.__setattr__(self, "tI", np.asarray(tI, dtype=float))
        else:
            object.__setattr__(self, "tP", np.asarray(self.tP, dtype=float))
            object.__setattr__(self, "tI", np.asarray(self.tI, dtype=float))

    @property
    def nP(self) -> int:
        return int(self.tP.size)

    @property
    def nI(self) -> int:
        return int(self.tI.size)

    @property
    def n_obs(self) -> int:
        return self.nP + self.nI

    @property
    def dim(self) -> int:
        return len(self.param_names)


def sample_prior(spec: AmortizedWK2Spec, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` parameter vectors from the independent uniform hard-block prior."""

    u = rng.uniform(size=(n, spec.dim))
    return spec.low[None, :] + u * (spec.high - spec.low)[None, :]


def _cov_from_theta(spec: AmortizedWK2Spec, row: np.ndarray) -> np.ndarray:
    R, C, rho, alpha, sigmaP, sigmaI = (float(v) for v in row[:6])
    if spec.kind == "nodelta":
        return wk2_cov_nodelta_numpy(
            spec.tP, spec.tI, rho, alpha, sigmaP, sigmaI, R, C, jitter=spec.jitter
        )
    rho_d, alpha_d = float(row[6]), float(row[7])
    return wk2_cov_delta_numpy(
        spec.tP, spec.tI, rho, alpha, sigmaP, sigmaI, rho_d, alpha_d, R, C, jitter=spec.jitter
    )


def simulate_one(
    spec: AmortizedWK2Spec,
    row: np.ndarray,
    rng: np.random.Generator,
    mu_wk2: float | None = None,
) -> np.ndarray:
    """Simulate one observation vector ``x = [yP, yI]`` from the WK2 PI-GP."""

    if mu_wk2 is None:
        mu_wk2 = float(rng.normal(spec.mu_wk2_mean, spec.mu_wk2_sd))
    R = float(row[0])
    mean = wk2_mean_numpy(mu_wk2, R, spec.nP, spec.nI)
    cov = _cov_from_theta(spec, row)
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal(spec.n_obs)
    return mean + L @ z


def simulate_batch(
    spec: AmortizedWK2Spec,
    theta: np.ndarray,
    rng: np.random.Generator,
    return_mu: bool = False,
):
    """Simulate a batch of observation vectors, one per row of ``theta``.

    ``mu_wk2`` is drawn from the nuisance prior independently per row, so the
    learned posterior over ``theta`` marginalizes it.
    """

    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    n = theta.shape[0]
    mu = rng.normal(spec.mu_wk2_mean, spec.mu_wk2_sd, size=n)
    x = np.empty((n, spec.n_obs), dtype=float)
    for i in range(n):
        x[i] = simulate_one(spec, theta[i], rng, mu_wk2=float(mu[i]))
    return (x, mu) if return_mu else x


def recover_mu_wk2(
    spec: AmortizedWK2Spec,
    row: np.ndarray,
    y: np.ndarray,
    prior_mean: float | None = None,
    prior_sd: float | None = None,
) -> tuple[float, float]:
    """Exact Gaussian conditional ``mu_wk2 | (theta, y)`` (CONJUGACY.md §1b).

    With ``mu = mu_wk2 * v``, ``v = [1_{nP}; (1/R) 1_{nI}]`` and fixed ``K``,
    returns the posterior ``(mean, sd)`` for a ``N(prior_mean, prior_sd^2)`` prior
    on ``mu_wk2`` (defaults to the spec's nuisance prior).
    """

    m0 = spec.mu_wk2_mean if prior_mean is None else float(prior_mean)
    s0 = spec.mu_wk2_sd if prior_sd is None else float(prior_sd)
    R = float(row[0])
    v = np.concatenate([np.ones(spec.nP), np.full(spec.nI, 1.0 / R)])
    K = _cov_from_theta(spec, row)
    Kiv = np.linalg.solve(K, v)
    Kiy = np.linalg.solve(K, np.asarray(y, dtype=float))
    prec = float(v @ Kiv) + 1.0 / s0**2
    mean = (float(v @ Kiy) + m0 / s0**2) / prec
    return mean, float(np.sqrt(1.0 / prec))
