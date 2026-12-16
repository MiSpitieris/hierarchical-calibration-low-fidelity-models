"""The WK2 and WK3 simulators of the paper's original R code (WK2and3_sim_fn.R), ported to Python.

Both simulators turn an inflow waveform Q(t) into pressure P(t) through the
Windkessel impedance in the frequency domain, exactly as the R functions do.
"""

from __future__ import annotations

import numpy as np


def _angular_frequencies(time: np.ndarray) -> np.ndarray:
    d = time[1] - time[0]
    n = len(time)
    if n % 2 == 0:
        f = np.concatenate([np.arange(0, n // 2), np.arange(-n // 2, 0)]) / (d * n)
    else:
        f = np.concatenate([np.arange(0, (n - 1) // 2 + 1), np.arange(-(n - 1) // 2, 0)]) / (d * n)
    return 2 * np.pi * f


def wk2_simulate(flow, time, R: float, C: float) -> np.ndarray:
    """Pressure from the 2-element Windkessel model (``WK2_simulate`` in R)."""

    w = _angular_frequencies(np.asarray(time, dtype=float))
    Z = R / (1.0 + 1j * w * R * C)
    return np.real(np.fft.ifft(Z * np.fft.fft(np.asarray(flow, dtype=float))))


def wk3_simulate(flow, time, R: float, C: float, Z: float) -> np.ndarray:
    """Pressure from the 3-element Windkessel model (``WK3_simulate`` in R).

    ``R`` is the peripheral resistance R2 and ``Z`` the aortic impedance R1.
    """

    w = _angular_frequencies(np.asarray(time, dtype=float))
    impedance = (Z + R + 1j * w * R * C * Z) / (1.0 + 1j * w * R * C)
    return np.real(np.fft.ifft(impedance * np.fft.fft(np.asarray(flow, dtype=float))))


def fit_wk2_pressure(flow, time, pressure, start=(1.0, 1.0)) -> np.ndarray:
    """WK2 parameters (R, C) whose pressure best fits ``pressure`` for the same inflow
    (least squares over the cycle): the projection of a pressure curve onto WK2."""

    from scipy.optimize import least_squares

    residual = lambda theta: wk2_simulate(flow, time, theta[0], theta[1]) - np.asarray(pressure, dtype=float)
    return least_squares(residual, x0=start, bounds=([0.05, 0.05], [10, 10])).x


def fit_wk2_flow(flow, time, pressure) -> np.ndarray:
    """WK2 parameters (R, C) that best satisfy Q = P / R + C dP/dt for the given
    curves (least squares on the flow, linear in 1/R and C)."""

    pressure = np.asarray(pressure, dtype=float)
    w = _angular_frequencies(np.asarray(time, dtype=float))
    dP = np.real(np.fft.ifft(1j * w * np.fft.fft(pressure)))  # derivative of the periodic pressure
    (inv_R, C), *_ = np.linalg.lstsq(np.column_stack([pressure, dP]), np.asarray(flow, dtype=float), rcond=None)
    return np.array([1 / inv_R, C])
