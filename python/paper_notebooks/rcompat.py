"""R-compatible helpers, so that the notebooks simulate the same data as the paper's original R code.

``RRandom`` reproduces R's default random number generator (Mersenne-Twister,
``normal.kind = "Inversion"``, ``sample.kind = "Rejection"``, R >= 3.6), so
``set_seed``/``runif``/``rnorm``/``sample`` give the same numbers as R's
``set.seed``/``runif``/``rnorm``/``sample``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import ndtri

_MT_N = 624
_I2_32M1 = 2.328306437080797e-10  # 1 / (2^32 - 1), R's fixup constant
_BIG = 134217728  # 2^27, R's INVERSION precision boost


class RRandom:
    """R's default RNG. Call ``set_seed`` first, as with ``set.seed`` in R."""

    def __init__(self, seed: int | None = None):
        self._bitgen = np.random.MT19937(0)
        if seed is not None:
            self.set_seed(seed)

    def set_seed(self, seed: int) -> None:
        # RNG_Init in R's src/main/RNG.c: 50 scrambling steps of an LCG, then
        # 625 more; the last 624 values are the Mersenne-Twister state.
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        state = np.empty(_MT_N + 1, dtype=np.uint32)
        for j in range(_MT_N + 1):
            s = (69069 * s + 1) & 0xFFFFFFFF
            state[j] = s
        self._bitgen.state = {
            "bit_generator": "MT19937",
            "state": {"key": state[1:], "pos": _MT_N},
        }

    def unif_rand(self) -> float:
        x = float(self._bitgen.random_raw()) * 2.3283064365386963e-10
        if x <= 0.0:
            return 0.5 * _I2_32M1
        if 1.0 - x <= 0.0:
            return 1.0 - 0.5 * _I2_32M1
        return x

    def norm_rand(self) -> float:
        u = self.unif_rand()
        u = int(_BIG * u) + self.unif_rand()
        return float(ndtri(u / _BIG))

    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> np.ndarray:
        return np.array([min + (max - min) * self.unif_rand() for _ in range(n)])

    def rnorm(self, n: int, mean: float = 0.0, sd: float = 1.0) -> np.ndarray:
        return np.array([mean + sd * self.norm_rand() for _ in range(n)])

    def _unif_index(self, dn: int) -> int:
        # R_unif_index with sample.kind = "Rejection"
        if dn <= 0:
            return 0
        bits = int(np.ceil(np.log2(dn)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(np.floor(self.unif_rand() * 65536))
            dv = v & ((1 << bits) - 1)
            if dv < dn:
                return dv

    def sample(self, x, size: int | None = None, replace: bool = False) -> np.ndarray:
        """``sample(x, size, replace)`` with equal probabilities."""

        x = np.asarray(x)
        n = x.size
        size = n if size is None else int(size)
        if replace or size < 2:
            return x[[self._unif_index(n) for _ in range(size)]]
        pool = list(range(n))
        picked = []
        for _ in range(size):
            j = self._unif_index(n)
            picked.append(pool[j])
            n -= 1
            pool[j] = pool[n]
        return x[picked]


def seq_by(start: float, stop: float, by: float) -> np.ndarray:
    """R's ``seq(from, to, by = by)``, including its clamp to ``to``."""

    n = int((stop - start) / by + 1e-10)
    x = start + np.arange(n + 1) * by
    return np.minimum(x, stop) if by > 0 else np.maximum(x, stop)


def round_index(n: int, length_out: int) -> np.ndarray:
    """``round(seq(1, n, length.out = length_out))`` as 0-based indices."""

    return np.rint(np.linspace(1, n, length_out)).astype(int) - 1


def read_rds(path: str | Path):
    """Read an ``.rds`` file; length-1 vectors become Python scalars."""

    import rdata

    return _simplify(rdata.read_rds(str(path)))


def _simplify(obj):
    if isinstance(obj, dict):
        return {str(k): _simplify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_simplify(v) for v in obj]
    if isinstance(obj, np.ndarray) and obj.shape == (1,):
        return obj[0].item()
    if hasattr(obj, "columns"):
        obj.columns = [str(c) for c in obj.columns]
    return obj
