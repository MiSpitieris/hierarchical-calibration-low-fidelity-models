"""Windkessel data loading and numerical simulators.

The FFT simulators mirror `WK_numerical_simulators/WK2and3_sim_fn.R`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .kernels import WK2IndividualData


@dataclass(frozen=True)
class InflowData:
    """Blood-flow waveform loaded from `Data/Inflow_time.rds`."""

    time: np.ndarray
    inflow: np.ndarray


@dataclass(frozen=True)
class WK3SimulationData:
    """Paper-style WK3 pressure simulation with sparse noisy observations."""

    observed: WK2IndividualData
    time: np.ndarray
    flow: np.ndarray
    pressure_true: np.ndarray
    pressure_indices: np.ndarray
    flow_indices: np.ndarray
    R: float
    C: float
    Z: float


def find_project_root(start: Path | None = None) -> Path:
    """Find the repository root from an arbitrary working directory."""

    if start is None:
        start = Path.cwd()
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "Data" / "Inflow_time.rds").exists() and (
            candidate / "WK_numerical_simulators" / "WK2and3_sim_fn.R"
        ).exists():
            return candidate
    raise FileNotFoundError("Could not locate the Learning-Physics-between-DTs project root")


def load_inflow_time(path: str | Path | None = None, scale: float | None = None) -> InflowData:
    """Load the blood-flow data used by `WK_simulation_study.Rmd`.

    Pass `scale=0.95` to reproduce the flow scaling in the R notebook.
    """

    try:
        import rdata
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Reading Data/Inflow_time.rds requires rdata. Install notebook "
            "dependencies with `python3 -m pip install -r python/requirements-notebooks.txt`."
        ) from exc

    if path is None:
        path = find_project_root() / "Data" / "Inflow_time.rds"
    df = rdata.read_rds(Path(path))
    time = np.asarray(df["time"], dtype=float)
    inflow = np.asarray(df["inflow"], dtype=float)
    if scale is not None:
        inflow = inflow * float(scale)
    return InflowData(time=time, inflow=inflow)


def wk2_simulate_pressure(flow: np.ndarray, time: np.ndarray, R: float, C: float) -> np.ndarray:
    """Simulate pressure from flow using the two-element Windkessel model."""

    flow = _as_1d_float("flow", flow)
    time = _as_1d_float("time", time)
    if flow.shape != time.shape:
        raise ValueError("flow and time must have the same shape")

    omega = _angular_frequencies(time)
    impedance = R / (1.0 + 1j * omega * R * C)
    return np.real(np.fft.ifft(impedance * np.fft.fft(flow)))


def wk3_simulate_pressure(
    flow: np.ndarray,
    time: np.ndarray,
    R: float,
    C: float,
    Z: float,
) -> np.ndarray:
    """Simulate pressure from flow using the three-element Windkessel model."""

    flow = _as_1d_float("flow", flow)
    time = _as_1d_float("time", time)
    if flow.shape != time.shape:
        raise ValueError("flow and time must have the same shape")

    omega = _angular_frequencies(time)
    impedance = (Z + R + 1j * omega * R * C * Z) / (1.0 + 1j * omega * R * C)
    return np.real(np.fft.ifft(impedance * np.fft.fft(flow)))


def simulate_wk3_observations_from_inflow(
    inflow: InflowData | None = None,
    R: float = 1.15,
    C: float = 1.0,
    Z: float = 0.05,
    nP: int = 12,
    nI: int = 14,
    n_cycles: int = 2,
    pressure_noise_sd: float = 4.0,
    flow_noise_sd: float = 10.0,
    seed: int = 123,
) -> WK3SimulationData:
    """Simulate one individual following `WK_simulation_study.Rmd`.

    WK3 generates the pressure truth, while the returned observed data are
    shaped for the independent WK2 PyMC models.
    """

    if inflow is None:
        inflow = load_inflow_time(scale=0.95)

    time = _as_1d_float("time", inflow.time)
    flow = _as_1d_float("flow", inflow.inflow)
    pressure_true = wk3_simulate_pressure(flow=flow, time=time, R=R, C=C, Z=Z)

    pressure_indices = _r_round_linspace_indices(time.size, nP)
    flow_indices = _r_round_linspace_indices(time.size, nI)
    pressure_clean = np.tile(pressure_true[pressure_indices], n_cycles)
    flow_clean = np.tile(flow[flow_indices], n_cycles)
    tP = np.tile(time[pressure_indices], n_cycles)
    tI = np.tile(time[flow_indices], n_cycles)

    rng = np.random.default_rng(seed)
    yP = pressure_clean + rng.normal(0.0, pressure_noise_sd, size=pressure_clean.size)
    yI = flow_clean + rng.normal(0.0, flow_noise_sd, size=flow_clean.size)

    return WK3SimulationData(
        observed=WK2IndividualData(tP=tP, tI=tI, yP=yP, yI=yI),
        time=time,
        flow=flow,
        pressure_true=pressure_true,
        pressure_indices=pressure_indices,
        flow_indices=flow_indices,
        R=R,
        C=C,
        Z=Z,
    )


def _angular_frequencies(time: np.ndarray) -> np.ndarray:
    dt = time[1] - time[0]
    n = time.size
    return 2.0 * np.pi * np.fft.fftfreq(n, d=dt)


def _r_round_linspace_indices(n: int, size: int) -> np.ndarray:
    """Approximate `round(seq(1, n, length.out=size))` as zero-based indices."""

    return np.rint(np.linspace(0, n - 1, size)).astype(int)


def _as_1d_float(name: str, values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size < 2:
        raise ValueError(f"{name} must contain at least two values")
    return arr
