"""Run the repository's Stan models with CmdStanPy, mirroring the rstan calls.

The Stan files are shared with the R notebooks. Several use array syntax that
Stan 2.33 removed, so this module requires CmdStan 2.32.x (the Stan version
behind rstan 2.32). Models are compiled from copies in ``.stan_build/`` so no
binaries end up next to the ``.stan`` files.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

import numpy as np

import cmdstanpy

REQUIRED_CMDSTAN = "2.32"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = Path(__file__).resolve().parent / ".stan_build"

_models: dict[str, cmdstanpy.CmdStanModel] = {}


def _hide_rejections(record: logging.LogRecord) -> bool:
    # Rejected proposals (e.g. a covariance that is not positive definite during
    # warmup) are routine for these GP models; the R notebooks hide them too.
    # Per-fit divergence warnings are dropped as well: the notebooks report
    # divergences for every model instead (``diagnostics`` or a count per loop).
    message = record.getMessage()
    return "Non-fatal error during sampling" not in message and "may have failed to converge" not in message


def setup_cmdstan() -> str:
    """Point CmdStanPy at CmdStan 2.32 (``$CMDSTAN`` or ``~/.cmdstan``)."""

    candidates = []
    if os.environ.get("CMDSTAN"):
        candidates.append(Path(os.environ["CMDSTAN"]))
    candidates += sorted(Path.home().glob(f".cmdstan/cmdstan-{REQUIRED_CMDSTAN}.*"), reverse=True)
    for path in candidates:
        if path.name.startswith(f"cmdstan-{REQUIRED_CMDSTAN}.") and (path / "makefile").exists():
            cmdstanpy.set_cmdstan_path(str(path))
            logger = cmdstanpy.utils.get_logger()
            logger.setLevel(logging.WARNING)
            if _hide_rejections not in logger.filters:
                logger.addFilter(_hide_rejections)
            return str(path)
    raise RuntimeError(
        f"CmdStan {REQUIRED_CMDSTAN}.x not found. Install it once with:\n"
        "  python -c \"import cmdstanpy; cmdstanpy.install_cmdstan(version='2.32.2')\"\n"
        "or set CMDSTAN to an existing cmdstan-2.32.x directory."
    )


def load_model(stan_file: str) -> cmdstanpy.CmdStanModel:
    """Compile (once) the model at ``stan_file``, a path relative to the repository."""

    if stan_file in _models:
        return _models[stan_file]
    source = PROJECT_ROOT / stan_file
    target = BUILD_DIR / stan_file
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_bytes() != source.read_bytes():
        shutil.copyfile(source, target)
    model = cmdstanpy.CmdStanModel(stan_file=str(target))
    _models[stan_file] = model
    return model


def _as_stan_data(data: dict) -> dict:
    """Write whole-number doubles as integers, as rstan does: R stores counts
    such as ``nP`` as doubles, which CmdStan rejects for ``int`` data."""

    out = {}
    for key, value in data.items():
        arr = np.asarray(value)
        if arr.dtype.kind == "f" and arr.size and np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)):
            value = arr.astype(np.int64) if arr.ndim else int(arr)
        out[key] = value
    return out


def stan(file: str, data: dict, chains: int = 4, iter: int = 2000, warmup: int | None = None,
         seed: int | None = None, control: dict | None = None) -> cmdstanpy.CmdStanMCMC:
    """NUTS sampling with the arguments of ``rstan::stan``.

    ``iter`` includes warmup (default ``iter // 2``), draws are kept from every
    chain, and ``control`` takes rstan's ``adapt_delta``, ``max_treedepth`` and
    ``stepsize``. Chains run in parallel, like ``options(mc.cores = chains)``.
    """

    warmup = iter // 2 if warmup is None else warmup
    control = dict(control or {})
    return load_model(file).sample(
        data=_as_stan_data(data),
        chains=chains,
        parallel_chains=chains,
        iter_warmup=warmup,
        iter_sampling=iter - warmup,
        seed=seed,
        adapt_delta=control.pop("adapt_delta", None),
        max_treedepth=control.pop("max_treedepth", None),
        step_size=control.pop("stepsize", None),
        show_progress=False,
        **control,
    )


def fixed_param(file: str, data: dict, seed: int = 123) -> cmdstanpy.CmdStanMCMC:
    """``stan(..., chains = 1, iter = 1, algorithm = "Fixed_param")``: one pass of
    generated quantities, used by the prediction models."""

    return load_model(file).sample(
        data=_as_stan_data(data), fixed_param=True, chains=1, iter_sampling=1, seed=seed,
        show_progress=False,
    )


def diagnostics(fit: cmdstanpy.CmdStanMCMC, params: list[str]) -> str:
    """One-line convergence summary: divergences, max R-hat and min ESS."""

    summary = fit.summary()
    rows = summary.loc[[i for i in summary.index if i.split("[")[0] in params]]
    ess = rows["ESS_bulk"] if "ESS_bulk" in rows else rows["N_Eff"]
    divergences = int(np.sum(fit.divergences))
    return (f"divergent transitions: {divergences}, max R-hat: {rows['R_hat'].max():.3f}, "
            f"min ESS: {ess.min():.0f}  ({', '.join(params)})")
