"""Python port of WK_numerical_simulators/WK2and3_sim_fn.R.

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
