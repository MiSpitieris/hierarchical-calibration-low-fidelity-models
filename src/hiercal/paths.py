"""The folders of the repository, found from this file or, failing that, from the working directory.

Install the package with ``pip install -e .`` from the repository so that the folders are found from any working
directory. ``HIERCAL_ROOT`` overrides the search.
"""

from __future__ import annotations

import os
from pathlib import Path


def _is_root(path: Path) -> bool:
    return (path / "stan").is_dir() and (path / "data").is_dir() and (path / "pyproject.toml").is_file()


def _find_root() -> Path:
    if os.environ.get("HIERCAL_ROOT"):
        return Path(os.environ["HIERCAL_ROOT"]).expanduser().resolve()
    checkout = Path(__file__).resolve().parents[2]  # src/hiercal/paths.py in a checkout
    if _is_root(checkout):
        return checkout
    for path in [Path.cwd(), *Path.cwd().parents]:
        if _is_root(path):
            return path
    raise RuntimeError("cannot find the repository: install it with `pip install -e .` or set HIERCAL_ROOT")


ROOT = _find_root()
DATA = ROOT / "data"
STAN = ROOT / "stan"
NOTEBOOKS = ROOT / "notebooks"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BUILD = ROOT / ".stan_build"  # compiled Stan models, ignored by git
