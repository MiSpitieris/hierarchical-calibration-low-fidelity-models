"""Evaluation for the amortized NPE: calibration, vs-NUTS, and timing.

- ``sbc``             : simulation-based calibration (the key correctness check).
- ``nuts_reference``  : exact NUTS posterior under the *same* prior/likelihood.
- ``compare_to_nuts`` : marginal summary table, NPE vs NUTS, on one subject.

NUTS uses a PyMC model built to match the amortization spec exactly (uniform
hard-block priors + Normal ``mu_wk2`` + the package's WK2 kernel), so the two
posteriors are directly comparable.
"""

from __future__ import annotations

import numpy as np

from .simulator import AmortizedWK2Spec, sample_prior, simulate_batch


def sbc(npe, spec: AmortizedWK2Spec, n_trials: int = 200, n_posterior: int = 400, seed: int = 0):
    """Simulation-based calibration.

    Draw ``theta* ~ prior``, simulate ``x``, draw ``n_posterior`` NPE samples,
    and rank ``theta*`` among them per dimension. Calibrated inference ⇒ ranks
    are Uniform. Returns ``(ranks, ks_pvalues)`` with one KS-vs-uniform p-value
    per parameter (large p ⇒ consistent with calibration).
    """

    from scipy import stats

    rng = np.random.default_rng(seed)
    theta_star = sample_prior(spec, n_trials, rng)
    x = simulate_batch(spec, theta_star, rng)
    d = spec.dim
    ranks = np.zeros((n_trials, d), dtype=int)
    for i in range(n_trials):
        s = npe.sample(x[i], n=n_posterior, seed=i)
        ranks[i] = (s < theta_star[i][None, :]).sum(axis=0)
    u = (ranks + 0.5) / (n_posterior + 1)
    pvals = np.array([float(stats.kstest(u[:, k], "uniform").pvalue) for k in range(d)])
    return ranks, pvals


def nuts_reference(
    spec: AmortizedWK2Spec,
    y: np.ndarray,
    draws: int = 600,
    tune: int = 600,
    chains: int = 2,
    target_accept: float = 0.9,
    seed: int = 0,
    jitter: float = 1e-6,
):
    """Exact NUTS posterior under the same prior/likelihood as the NPE."""

    import pymc as pm
    import pytensor.tensor as pt

    from ..models import _wk2_cov_delta_pt, _wk2_cov_nodelta_pt, _wk2_mean_pt

    y = np.asarray(y, dtype=float)
    with pm.Model() as model:
        p = {
            name: pm.Uniform(name, float(spec.low[k]), float(spec.high[k]))
            for k, name in enumerate(spec.param_names)
        }
        mu_wk2 = pm.Normal("mu_wk2", spec.mu_wk2_mean, spec.mu_wk2_sd)
        mean = _wk2_mean_pt(pt, mu_wk2, p["R"], spec.nP, spec.nI)
        if spec.kind == "nodelta":
            K = _wk2_cov_nodelta_pt(
                pt, spec.tP, spec.tI, p["rho"], p["alpha"], p["sigmaP"], p["sigmaI"], p["R"], p["C"]
            )
        else:
            K = _wk2_cov_delta_pt(
                pt, spec.tP, spec.tI, p["rho"], p["alpha"], p["sigmaP"], p["sigmaI"],
                p["rho_d"], p["alpha_d"], p["R"], p["C"],
            )
        K = K + jitter * pt.eye(spec.n_obs)
        chol = pt.linalg.cholesky(K)
        pm.MvNormal("y", mu=mean, chol=chol, observed=y)
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, target_accept=target_accept,
            random_seed=seed, progressbar=False,
        )
    return idata


def compare_to_nuts(npe, spec: AmortizedWK2Spec, y: np.ndarray, truth=None, n_npe: int = 2000, **nuts_kwargs):
    """Return a per-parameter marginal summary table, NPE vs NUTS."""

    import pandas as pd

    npe_post = npe.sample_with_mu(y, n=n_npe, seed=0)
    idata = nuts_reference(spec, y, **nuts_kwargs)
    post = idata.posterior

    names = list(spec.param_names) + ["mu_wk2"]
    rows = []
    for name in names:
        a = np.asarray(npe_post[name])
        b = post[name].values.reshape(-1)
        row = {"param": name}
        if truth is not None and name in truth:
            row["truth"] = truth[name]
        row.update({
            "npe_mean": a.mean(), "nuts_mean": b.mean(),
            "npe_sd": a.std(), "nuts_sd": b.std(),
            "npe_q05": np.quantile(a, 0.05), "nuts_q05": np.quantile(b, 0.05),
            "npe_q95": np.quantile(a, 0.95), "nuts_q95": np.quantile(b, 0.95),
        })
        rows.append(row)
    return pd.DataFrame(rows), idata
