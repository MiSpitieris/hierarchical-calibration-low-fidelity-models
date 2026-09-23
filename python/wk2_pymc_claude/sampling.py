"""Sampling helper with selectable NUTS backend.

This wraps ``pm.sample`` with sensible defaults and lets you switch the NUTS
backend by name. **It defaults to PyMC's built-in sampler**, which is the right
choice for the notebook-scale models here -- see the benchmark note below.

Backend benchmark (this repo, macOS arm64, nodelta model, 250 tune + 250 draws,
2 chains)::

    backend          wall time   max r_hat   min ess_bulk
    pymc  (ta=0.90)      219 s        1.02          310     <- converges
    nutpie (ta=0.90)     366 s        2.94            2      <- does NOT mix
    nutpie (ta=0.95)     381 s        2.88            2      <- does NOT mix

On these small dense-GP models the compiled ``nutpie`` backend was both slower
(its compile + per-draw overhead is not amortized at this size) and mixed far
worse -- its chains settle in different basins of the ridged ``alpha``/``sigma``
posterior. So contrary to the usual "compiled backend is faster" rule of thumb,
PyMC is the better default here. Compiled backends (``nutpie``, ``numpyro``,
``blackjax``) remain available as an explicit opt-in and are worth trying as the
models scale up (more subjects, more observations, many more draws), where their
fixed overhead pays off -- but verify ``r_hat``/``ess`` before trusting them.
"""

from __future__ import annotations

import importlib.util

# Preference order when resolving "auto" to a compiled backend, fastest first.
_PREFERRED_BACKENDS = ("nutpie", "numpyro", "blackjax")

# Each compiled backend needs a compiler dependency to actually sample a PyMC
# model. ``nutpie`` defaults to compiling the PyTensor logp through numba; the
# JAX backends need jax. We require these so a backend is only offered when it
# can really run -- otherwise ``pm.sample(nuts_sampler=...)`` crashes at sample
# time even though the package imports fine.
_BACKEND_REQUIREMENTS = {
    "nutpie": ("nutpie", "numba"),
    "numpyro": ("numpyro", "jax"),
    "blackjax": ("blackjax", "jax"),
}


def _backend_usable(name: str) -> bool:
    return all(importlib.util.find_spec(dep) is not None for dep in _BACKEND_REQUIREMENTS[name])


def available_backends() -> list[str]:
    """Return the usable NUTS backends, fastest-preferred first.

    A compiled backend is listed only when both it and its compiler dependency
    (numba for nutpie, jax for the others) are importable. ``"pymc"`` (the
    built-in sampler) is always available and listed last. Note that being
    *usable* is not a recommendation -- see the module docstring benchmark.
    """

    found = [name for name in _PREFERRED_BACKENDS if _backend_usable(name)]
    found.append("pymc")
    return found


def resolve_backend(nuts_sampler: str = "auto") -> str:
    """Resolve a backend choice to a concrete name.

    ``"auto"`` returns the fastest *installed* compiled backend (or ``"pymc"``
    if none is usable). Any other value is returned unchanged. ``sample()`` does
    not pass ``"auto"`` by default -- it defaults to ``"pymc"`` -- so reaching a
    compiled backend is an explicit choice.
    """

    if nuts_sampler != "auto":
        return nuts_sampler
    return available_backends()[0]


def sample(
    model,
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    target_accept: float = 0.9,
    nuts_sampler: str = "pymc",
    random_seed: int | None = 123,
    **kwargs,
):
    """Sample ``model`` with a selectable NUTS backend.

    Parameters mirror ``pm.sample``. ``nuts_sampler`` defaults to ``"pymc"``
    (the built-in sampler), which converged reliably and fastest on these
    notebook-scale models in benchmarking. Pass ``"nutpie"``/``"numpyro"``/
    ``"blackjax"`` to opt into a compiled backend, or ``"auto"`` to pick the
    fastest installed one -- and check ``r_hat``/``ess`` when you do, since the
    compiled backends mixed worse here (see module docstring).
    """

    import pymc as pm

    backend = resolve_backend(nuts_sampler)

    with model:
        return pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            nuts_sampler=backend,
            random_seed=random_seed,
            **kwargs,
        )
