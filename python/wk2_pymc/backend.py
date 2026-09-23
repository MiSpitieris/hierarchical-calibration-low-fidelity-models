"""Runtime backend configuration for PyTensor model compilation."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def configure_pytensor_blas() -> str | None:
    """Point PyTensor at a local OpenBLAS library when no BLAS is configured.

    PyTensor falls back to a slow NumPy C-API implementation when
    ``blas__ldflags`` is empty. This helper is intentionally conservative: it
    only sets ``PYTENSOR_FLAGS`` before PyTensor is imported, only when the user
    has not supplied their own ``blas__ldflags``, and only when a known local
    OpenBLAS installation is present.
    """

    if os.environ.get("WK2_PYMC_AUTO_BLAS", "1") == "0":
        return None
    if "pytensor" in sys.modules:
        return None

    flags = os.environ.get("PYTENSOR_FLAGS", "")
    if _has_pytensor_flag(flags, "blas__ldflags"):
        return None

    ldflags = _detect_openblas_ldflags()
    if not ldflags:
        return None

    os.environ["PYTENSOR_FLAGS"] = _append_pytensor_flag(
        flags,
        f"blas__ldflags={ldflags}",
    )
    return ldflags


def _detect_openblas_ldflags() -> str | None:
    for lib_dir in _candidate_openblas_lib_dirs():
        if (lib_dir / "libopenblas.dylib").exists() or (lib_dir / "libopenblas.so").exists():
            return f"-L{lib_dir} -lopenblas"
    return None


def _candidate_openblas_lib_dirs() -> tuple[Path, ...]:
    return (
        Path("/opt/homebrew/opt/openblas/lib"),
        Path("/usr/local/opt/openblas/lib"),
    )


def _has_pytensor_flag(flags: str, name: str) -> bool:
    for item in flags.split(","):
        key = item.strip().split("=", 1)[0]
        if key == name:
            return True
    return False


def _append_pytensor_flag(flags: str, item: str) -> str:
    flags = flags.strip()
    if not flags:
        return item
    return f"{flags},{item}"
