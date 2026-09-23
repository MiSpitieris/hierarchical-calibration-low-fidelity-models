"""Precomputed helpers for exact dense WK2 PyMC likelihoods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import WK2IndividualData, WK2PopulationData


@dataclass(frozen=True)
class WK2TimeDiffCache:
    """Constant time-difference arrays for one individual's WK2 covariance."""

    dPP2: np.ndarray
    dPI: np.ndarray
    dPI2: np.ndarray
    dII2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "dPP2", _as_2d_float("dPP2", self.dPP2))
        object.__setattr__(self, "dPI", _as_2d_float("dPI", self.dPI))
        object.__setattr__(self, "dPI2", _as_2d_float("dPI2", self.dPI2))
        object.__setattr__(self, "dII2", _as_2d_float("dII2", self.dII2))
        if self.dPP2.shape[0] != self.dPP2.shape[1]:
            raise ValueError("dPP2 must be square")
        if self.dII2.shape[0] != self.dII2.shape[1]:
            raise ValueError("dII2 must be square")
        if self.dPI.shape != self.dPI2.shape:
            raise ValueError("dPI and dPI2 must have the same shape")
        if self.dPI.shape != (self.nP, self.nI):
            raise ValueError("dPI must have shape (nP, nI)")

    @property
    def nP(self) -> int:
        return int(self.dPP2.shape[0])

    @property
    def nI(self) -> int:
        return int(self.dII2.shape[0])

    @property
    def n(self) -> int:
        return self.nP + self.nI


def precompute_wk2_time_differences(data: WK2IndividualData) -> WK2TimeDiffCache:
    """Precompute constant time differences for one individual."""

    dPP = data.tP[:, None] - data.tP[None, :]
    dPI = data.tP[:, None] - data.tI[None, :]
    dII = data.tI[:, None] - data.tI[None, :]
    return WK2TimeDiffCache(
        dPP2=dPP**2,
        dPI=dPI,
        dPI2=dPI**2,
        dII2=dII**2,
    )


def precompute_population_time_differences(
    data: WK2PopulationData,
) -> list[WK2TimeDiffCache]:
    """Precompute time differences for every subject in a population."""

    return [
        precompute_wk2_time_differences(data.individual(subject_index))
        for subject_index in range(data.Ns)
    ]


def _as_2d_float(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    return arr
