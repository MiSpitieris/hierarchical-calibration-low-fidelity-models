"""Run the repository's Stan models with CmdStanPy, with the arguments of ``rstan::stan``.

The paper's models were first run from R with rstan 2.32, and this module requires
CmdStan 2.32.x, the same Stan version. Models are compiled from copies in ``.stan_build/`` so no
binaries end up next to the ``.stan`` files.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
import time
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


_DIAG_FIELDS = ["notebook", "model", "fit", "chains", "iter", "warmup", "adapt_delta", "max_treedepth",
                "divergent", "max_treedepth_hit", "max_rhat", "max_rhat_parameter", "min_ess_bulk",
                "min_ess_tail", "parameters", "seconds"]

_diag_path: Path | None = None
_diag_label: str = ""
_diag_count: dict[str, int] = {}


def collect_diagnostics(path: str | Path, label: str) -> Path:
    """Record convergence diagnostics for every ``stan`` fit that follows.

    Each fit appends a row to the csv at ``path``: the notebook (``label``), the
    Stan file, the index of the fit within that model (the individual, in the
    models fitted one individual at a time), the sampler settings, the number of
    divergent transitions and of iterations that saturated the tree depth, the
    largest rank-normalized R-hat and the smallest bulk and tail effective
    sample sizes over all parameters \\citep{vehtari2021rank}, and the wall
    time. The appendix table is built from these files by
    ``diagnostics_table.py``.

    The models are fitted exactly as before; only the summaries are added, so a
    notebook run with and without this call gives the same draws.
    """

    global _diag_path, _diag_label
    _diag_path = Path(path)
    _diag_label = label
    _diag_count.clear()
    _diag_path.parent.mkdir(parents=True, exist_ok=True)
    with open(_diag_path, "w", newline="") as handle:
        csv.DictWriter(handle, _DIAG_FIELDS).writeheader()
    return _diag_path


# Predicted observations are not parameters. The prediction programs of the toy example are
# fitted with NUTS (Appendix C), and three of the four declare y_pred in the parameters block,
# so the generated-quantities rule below does not catch it.
_PREDICTIONS = {"y_pred", "y_P", "y_I"}

_DECLARATION = re.compile(
    r"^\s*(?:array\s*\[[^\]]*\]\s*)?"
    r"(?:real|int|vector|row_vector|matrix|simplex|unit_vector|ordered|positive_ordered|"
    r"corr_matrix|cov_matrix|cholesky_factor_corr|cholesky_factor_cov)\b"
    r"(?:\s*<[^>]*>)?(?:\s*\[[^\]]*\])?\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE)


def _generated_quantities(stan_file: str) -> set[str]:
    """The names declared in the ``generated quantities`` block of a model.

    The prediction programs are fitted with NUTS as well (Appendix~C), and their
    predictions are not parameters, so they are left out of the diagnostics."""

    source = (PROJECT_ROOT / stan_file).read_text()
    start = source.find("generated quantities")
    if start < 0:
        return set()
    depth, end = 0, len(source)
    for position in range(source.find("{", start), len(source)):
        if source[position] == "{":
            depth += 1
        elif source[position] == "}":
            depth -= 1
            if depth == 0:
                end = position
                break
    return set(_DECLARATION.findall(source[source.find("{", start):end]))


def _record_diagnostics(fit: cmdstanpy.CmdStanMCMC, stan_file: str, settings: dict, seconds: float) -> None:
    """Append one row of diagnostics for ``fit``; a no-op unless
    ``collect_diagnostics`` has been called."""

    if _diag_path is None:
        return
    import arviz as az  # only the diagnostics run needs it

    model = Path(stan_file).stem
    index = _diag_count.get(model, 0)
    _diag_count[model] = index + 1
    # az.summary rounds to two significant figures, so the diagnostics are taken from the
    # functions themselves: rank-normalized split R-hat and bulk and tail ESS, over every
    # parameter and every element of the vector parameters.
    draws = az.from_cmdstanpy(fit)
    generated = _generated_quantities(stan_file) | _PREDICTIONS
    rhat = {name: np.asarray(values) for name, values in az.rhat(draws)["/posterior"].to_dataset().items()
            if name not in generated}
    bulk = [np.asarray(values) for name, values in az.ess(draws, method="bulk")["/posterior"].to_dataset().items()
            if name not in generated]
    tail = [np.asarray(values) for name, values in az.ess(draws, method="tail")["/posterior"].to_dataset().items()
            if name not in generated]
    max_rhat, worst = -np.inf, ""
    for name, values in rhat.items():
        finite = values[np.isfinite(values)]
        if finite.size and finite.max() > max_rhat:
            max_rhat = float(finite.max())
            position = np.unravel_index(int(np.nanargmax(values)), values.shape)
            worst = name + (f"[{','.join(str(i) for i in position)}]" if values.ndim else "")
    treedepth = fit.method_variables()["treedepth__"]
    depth = settings.get("max_treedepth") or 10
    row = {
        "notebook": _diag_label, "model": model, "fit": index,
        "chains": fit.chains, "iter": settings["iter"], "warmup": settings["warmup"],
        "adapt_delta": settings.get("adapt_delta") or "", "max_treedepth": settings.get("max_treedepth") or "",
        "divergent": int(np.sum(fit.divergences)), "max_treedepth_hit": int(np.sum(treedepth >= depth)),
        "max_rhat": round(max_rhat, 4), "max_rhat_parameter": worst,
        "min_ess_bulk": round(float(min(v[np.isfinite(v)].min() for v in bulk if np.isfinite(v).any())), 1),
        "min_ess_tail": round(float(min(v[np.isfinite(v)].min() for v in tail if np.isfinite(v).any())), 1),
        "parameters": sum(int(values.size) for values in rhat.values()), "seconds": round(seconds, 1),
    }
    with open(_diag_path, "a", newline="") as handle:
        csv.DictWriter(handle, _DIAG_FIELDS).writerow(row)


def stan(file: str, data: dict, chains: int = 4, iter: int = 2000, warmup: int | None = None,
         seed: int | None = None, control: dict | None = None) -> cmdstanpy.CmdStanMCMC:
    """NUTS sampling with the arguments of ``rstan::stan``.

    ``iter`` includes warmup (default ``iter // 2``), draws are kept from every
    chain, and ``control`` takes rstan's ``adapt_delta``, ``max_treedepth`` and
    ``stepsize``. Chains run in parallel, like ``options(mc.cores = chains)``.
    """

    warmup = iter // 2 if warmup is None else warmup
    control = dict(control or {})
    adapt_delta = control.pop("adapt_delta", None)
    max_treedepth = control.pop("max_treedepth", None)
    step_size = control.pop("stepsize", None)
    started = time.perf_counter()
    fit = load_model(file).sample(
        data=_as_stan_data(data),
        chains=chains,
        parallel_chains=chains,
        iter_warmup=warmup,
        iter_sampling=iter - warmup,
        seed=seed,
        adapt_delta=adapt_delta,
        max_treedepth=max_treedepth,
        step_size=step_size,
        show_progress=False,
        **control,
    )
    _record_diagnostics(fit, file, dict(iter=iter, warmup=warmup, adapt_delta=adapt_delta,
                                        max_treedepth=max_treedepth), time.perf_counter() - started)
    return fit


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
