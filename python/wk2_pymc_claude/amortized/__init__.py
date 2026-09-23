"""Amortized inference across subjects for the WK2 PI-GP models.

A single inference network maps one subject's data ``(yP, yI)`` (with shared,
known observation times) to a posterior over its WK2 parameters, trained once
and reused per subject with a forward pass.

Design: see ``AMORTIZATION.md``. The generative core here (``spec``, ``simulator``)
depends only on numpy + the package kernels; the neural posterior estimator
(``npe``) additionally requires torch + sbi.
"""

from .simulator import (
    AmortizedWK2Spec,
    recover_mu_wk2,
    sample_prior,
    simulate_batch,
    simulate_one,
)

__all__ = [
    "AmortizedWK2Spec",
    "recover_mu_wk2",
    "sample_prior",
    "simulate_batch",
    "simulate_one",
]
