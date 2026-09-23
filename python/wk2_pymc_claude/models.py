"""PyMC model builders for the WK2 models (efficiency-tuned variant).

This is a modified copy of ``wk2_pymc.models`` with three high-impact changes
relative to the original port. The priors, bounds, and likelihood values are
unchanged -- only the computational graph and the recommended sampler differ:

1. Delta covariance blocks are added with ``pt.set_subtensor`` instead of
   slicing the assembled matrix into four blocks and re-concatenating it.
2. The dense hierarchical likelihood is fully vectorized: one batched
   ``(Ns, n, n)`` covariance, a single batched Cholesky, and one batched
   ``MvNormal`` replace the per-subject Python loop and ``Ns`` separate ops.
   The total log density is identical (sum over subjects); only the observed
   node is named ``y`` instead of ``y_1 ... y_Ns``.
3. Sampling is meant to be driven through ``wk2_pymc_claude.sampling.sample``,
   which defaults to PyMC's built-in NUTS; compiled backends such as
   ``nutpie`` are opt-in (they were slower and mixed worse in benchmarks).

The NumPy reference modules (kernels, fitc, exact, simulation, windkessel) are
byte-for-byte copies of the original port.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .exact import WK2TimeDiffCache, precompute_population_time_differences, precompute_wk2_time_differences
from .fitc import WK2InducingPoints
from .kernels import WK2IndividualData, WK2PopulationData


def build_wk2_nodelta_model(data: WK2IndividualData, jitter: float = 0.0):
    """Build the PyMC equivalent of STAN/WK2/WK2_nodelta.stan."""

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.TruncatedNormal("alpha", mu=0.0, sigma=20.0, lower=5.0)
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=20.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K = _wk2_cov_nodelta_pt(pt, data.tP, data.tI, rho, alpha, sigmaP, sigmaI, R, C)
        if jitter:
            K = K + float(jitter) * pt.eye(data.nP + data.nI)
        chol = pt.linalg.cholesky(K)

        pm.MvNormal("y", mu=mu, chol=chol, observed=data.y)

    return model


def build_wk2_delta_model(data: WK2IndividualData, jitter: float = 0.0):
    """Build the PyMC equivalent of STAN/WK2/WK2_delta.stan."""

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.HalfNormal("alpha", sigma=20.0)
        rho_d = pm.HalfNormal("rho_d", sigma=1.0 / 3.0)
        alpha_d = pm.HalfNormal("alpha_d", sigma=20.0)
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=20.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K = _wk2_cov_delta_pt(
            pt, data.tP, data.tI, rho, alpha, sigmaP, sigmaI, rho_d, alpha_d, R, C
        )
        if jitter:
            K = K + float(jitter) * pt.eye(data.nP + data.nI)
        chol = pt.linalg.cholesky(K)

        pm.MvNormal("y", mu=mu, chol=chol, observed=data.y)

    return model


def build_wk2_nodelta_exact_fast_model(
    data: WK2IndividualData,
    jitter: float = 0.0,
):
    """Build an exact no-discrepancy WK2 model with a smaller PyTensor graph.

    This is the same dense GP likelihood as `build_wk2_nodelta_model`, but it
    precomputes fixed time differences and uses a direct Cholesky log-density
    `pm.Potential` instead of the generic `pm.MvNormal` wrapper.
    """

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))
    cache = precompute_wk2_time_differences(data)

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.TruncatedNormal("alpha", mu=0.0, sigma=20.0, lower=5.0)
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=20.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K = _wk2_cov_nodelta_from_cache_pt(pt, cache, rho, alpha, sigmaP, sigmaI, R, C)
        logp = _mvn_cholesky_logp_pt(pt, data.y, mu, K, jitter=jitter)
        pm.Potential("y_exact", logp)

    return model


def build_wk2_delta_exact_fast_model(
    data: WK2IndividualData,
    jitter: float = 0.0,
):
    """Build an exact pressure-discrepancy WK2 model with a smaller graph."""

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))
    cache = precompute_wk2_time_differences(data)

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.HalfNormal("alpha", sigma=20.0)
        rho_d = pm.HalfNormal("rho_d", sigma=1.0 / 3.0)
        alpha_d = pm.HalfNormal("alpha_d", sigma=20.0)
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=20.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K = _wk2_cov_delta_from_cache_pt(
            pt, cache, rho, alpha, sigmaP, sigmaI, rho_d, alpha_d, R, C
        )
        logp = _mvn_cholesky_logp_pt(pt, data.y, mu, K, jitter=jitter)
        pm.Potential("y_exact", logp)

    return model


def build_wk2_nodelta_fitc_model(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
    stan_cholesky_logdet: bool = False,
):
    """Build a fixed-inducing FITC approximation to the no-discrepancy WK2 model.

    The likelihood is equivalent to a Gaussian with covariance
    Q_ff + diag(K_ff - diag(Q_ff)) + Sigma, evaluated with Woodbury algebra.
    Set `stan_cholesky_logdet=True` only to mirror the Section 7 Stan files'
    Cholesky determinant convention exactly.
    """

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.TruncatedNormal("alpha", mu=0.0, sigma=20.0, lower=0.0, upper=100.0)
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.TruncatedNormal("sigmaP", mu=0.0, sigma=3.0, lower=0.01, upper=10.0)
        sigmaI = pm.TruncatedNormal("sigmaI", mu=0.0, sigma=4.0, lower=0.01, upper=20.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K_fu = _wk2_cross_cov_nodelta_pt(
            pt, data.tP, data.tI, inducing.zP, inducing.zI, rho, alpha, R, C
        )
        K_uu = _wk2_cov_nodelta_pt(
            pt, inducing.zP, inducing.zI, rho, alpha, 0.0, 0.0, R, C
        )
        K_ff_diag = _wk2_latent_diag_nodelta_pt(pt, data.tP, data.tI, rho, alpha, R, C)
        noise_diag = pt.concatenate(
            [
                pt.ones(data.nP) * sigmaP**2,
                pt.ones(data.nI) * sigmaI**2,
            ]
        )
        logp = _fitc_logp_pt(
            pt=pt,
            y=data.y,
            mu=mu,
            K_fu=K_fu,
            K_uu=K_uu,
            K_ff_diag=K_ff_diag,
            noise_diag=noise_diag,
            m=inducing.mP + inducing.mI,
            jitter=jitter,
            diag_jitter=diag_jitter,
            stan_cholesky_logdet=stan_cholesky_logdet,
        )
        pm.Potential("y_fitc", logp)

    return model


def build_wk2_delta_fitc_model(
    data: WK2IndividualData,
    inducing: WK2InducingPoints,
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
    stan_cholesky_logdet: bool = False,
):
    """Build a fixed-inducing FITC approximation to the discrepancy WK2 model."""

    pm, pt = _require_pymc()
    yP_mean = float(np.mean(data.yP))

    with pm.Model() as model:
        rho = pm.TruncatedNormal("rho", mu=0.0, sigma=1.0 / 3.0, lower=0.05)
        alpha = pm.TruncatedNormal("alpha", mu=0.0, sigma=20.0, lower=0.0, upper=100.0)
        rho_d = pm.TruncatedNormal(
            "rho_d", mu=0.0, sigma=1.0 / 3.0, lower=0.05, upper=1.0
        )
        alpha_d = pm.TruncatedNormal(
            "alpha_d", mu=0.0, sigma=20.0, lower=0.0, upper=50.0
        )
        mu_wk2 = pm.TruncatedNormal(
            "mu_wk2", mu=yP_mean, sigma=20.0, lower=0.0, upper=400.0
        )
        sigmaP = pm.TruncatedNormal("sigmaP", mu=0.0, sigma=3.0, lower=0.01, upper=20.0)
        sigmaI = pm.TruncatedNormal("sigmaI", mu=0.0, sigma=6.0, lower=0.01, upper=100.0)
        R = pm.Uniform("R", lower=0.5, upper=3.0)
        C = pm.Uniform("C", lower=0.5, upper=3.0)

        mu = _wk2_mean_pt(pt, mu_wk2, R, data.nP, data.nI)
        K_fu = _wk2_cross_cov_delta_pt(
            pt,
            data.tP,
            data.tI,
            inducing.zP,
            inducing.zI,
            rho,
            alpha,
            rho_d,
            alpha_d,
            R,
            C,
        )
        K_uu = _wk2_cov_delta_pt(
            pt,
            inducing.zP,
            inducing.zI,
            rho,
            alpha,
            0.0,
            0.0,
            rho_d,
            alpha_d,
            R,
            C,
        )
        K_ff_diag = _wk2_latent_diag_delta_pt(
            pt, data.tP, data.tI, rho, alpha, rho_d, alpha_d, R, C
        )
        noise_diag = pt.concatenate(
            [
                pt.ones(data.nP) * sigmaP**2,
                pt.ones(data.nI) * sigmaI**2,
            ]
        )
        logp = _fitc_logp_pt(
            pt=pt,
            y=data.y,
            mu=mu,
            K_fu=K_fu,
            K_uu=K_uu,
            K_ff_diag=K_ff_diag,
            noise_diag=noise_diag,
            m=inducing.mP + inducing.mI,
            jitter=jitter,
            diag_jitter=diag_jitter,
            stan_cholesky_logdet=stan_cholesky_logdet,
        )
        pm.Potential("y_fitc", logp)

    return model


def build_wk2_common_delta_hierarchical_model(
    data: WK2PopulationData,
    jitter: float = 1e-9,
):
    """Build the PyMC equivalent of STAN/WK2/WK2_common_delta.stan.

    This model shares physical-parameter hyperpriors across subjects and uses
    one common pressure-discrepancy length scale/amplitude for every subject.
    """

    pm, pt = _require_pymc()

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d = pm.Truncated("rho_d", pm.InverseGamma.dist(alpha=2.0, beta=0.5), lower=0.05, upper=1.0)
        alpha_d = pm.TruncatedNormal("alpha_d", mu=0.0, sigma=20.0, lower=5.0, upper=40.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        # Present in the Stan file but not used in transformed parameters.
        pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0)
        pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
        )

    return model


def build_wk2_shared_delta_hierarchical_model(
    data: WK2PopulationData,
    jitter: float = 1e-9,
    mirror_stan_double_delta: bool = False,
):
    """Build the PyMC equivalent of STAN/WK2/WK2_shared_delta.stan.

    The pressure-discrepancy covariance block is added once, as in the Stan
    file. `mirror_stan_double_delta=True` adds it twice, reproducing a bug the
    Stan file had before 2026-09-23, for comparison with runs made with it.
    """

    pm, pt = _require_pymc()

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d_m = pm.InverseGamma("rho_d_m", alpha=2.0, beta=0.5)
        rho_d_s = pm.HalfNormal("rho_d_s", sigma=0.5)
        alpha_d_m = pm.HalfNormal("alpha_d_m", sigma=20.0)
        alpha_d_s = pm.HalfNormal("alpha_d_s", sigma=10.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        rho_d_tilde = pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_d_tilde = pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        rho_d = pm.Deterministic("rho_d", pt.exp(pt.log(rho_d_m) + rho_d_s * rho_d_tilde))
        alpha_d = pm.Deterministic(
            "alpha_d", pt.exp(pt.log(alpha_d_m) + alpha_d_s * alpha_d_tilde)
        )
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
            delta_multiplier=2.0 if mirror_stan_double_delta else 1.0,
        )

    return model


def build_wk2_common_delta_hierarchical_exact_fast_model(
    data: WK2PopulationData,
    jitter: float = 1e-9,
):
    """Build the exact common-delta hierarchy with precomputed time differences."""

    pm, pt = _require_pymc()
    caches = precompute_population_time_differences(data)

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d = pm.Truncated("rho_d", pm.InverseGamma.dist(alpha=2.0, beta=0.5), lower=0.05, upper=1.0)
        alpha_d = pm.TruncatedNormal("alpha_d", mu=0.0, sigma=20.0, lower=5.0, upper=40.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        # Present in the Stan file but not used in transformed parameters.
        pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0)
        pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_exact_fast_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            caches=caches,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
        )

    return model


def build_wk2_shared_delta_hierarchical_exact_fast_model(
    data: WK2PopulationData,
    jitter: float = 1e-9,
    mirror_stan_double_delta: bool = False,
):
    """Build the exact shared-delta hierarchy with precomputed time differences."""

    pm, pt = _require_pymc()
    caches = precompute_population_time_differences(data)

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d_m = pm.InverseGamma("rho_d_m", alpha=2.0, beta=0.5)
        rho_d_s = pm.HalfNormal("rho_d_s", sigma=0.5)
        alpha_d_m = pm.HalfNormal("alpha_d_m", sigma=20.0)
        alpha_d_s = pm.HalfNormal("alpha_d_s", sigma=10.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        rho_d_tilde = pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_d_tilde = pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        rho_d = pm.Deterministic("rho_d", pt.exp(pt.log(rho_d_m) + rho_d_s * rho_d_tilde))
        alpha_d = pm.Deterministic(
            "alpha_d", pt.exp(pt.log(alpha_d_m) + alpha_d_s * alpha_d_tilde)
        )
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_exact_fast_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            caches=caches,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
            delta_multiplier=2.0 if mirror_stan_double_delta else 1.0,
        )

    return model


def build_wk2_common_delta_hierarchical_fitc_model(
    data: WK2PopulationData,
    inducing: Sequence[WK2InducingPoints],
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
    stan_cholesky_logdet: bool = False,
):
    """Build a FITC approximation to `build_wk2_common_delta_hierarchical_model`.

    The hierarchy and priors match the exact common-delta builder. Only the
    per-subject dense GP likelihood is replaced with the fixed-inducing FITC
    likelihood.
    """

    pm, pt = _require_pymc()
    _validate_population_inducing(data, inducing)

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d = pm.Truncated("rho_d", pm.InverseGamma.dist(alpha=2.0, beta=0.5), lower=0.05, upper=1.0)
        alpha_d = pm.TruncatedNormal("alpha_d", mu=0.0, sigma=20.0, lower=5.0, upper=40.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        # Present in the Stan file but not used in transformed parameters.
        pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0)
        pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_fitc_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            inducing=inducing,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
            diag_jitter=diag_jitter,
            stan_cholesky_logdet=stan_cholesky_logdet,
        )

    return model


def build_wk2_shared_delta_hierarchical_fitc_model(
    data: WK2PopulationData,
    inducing: Sequence[WK2InducingPoints],
    jitter: float = 1e-9,
    diag_jitter: float = 1e-9,
    mirror_stan_double_delta: bool = False,
    stan_cholesky_logdet: bool = False,
):
    """Build a FITC approximation to `build_wk2_shared_delta_hierarchical_model`."""

    pm, pt = _require_pymc()
    _validate_population_inducing(data, inducing)

    with pm.Model() as model:
        sigmaP = pm.Uniform("sigmaP", lower=0.0, upper=10.0)
        sigmaI = pm.Uniform("sigmaI", lower=0.0, upper=20.0)

        rho_m = pm.InverseGamma("rho_m", alpha=2.0, beta=2.0)
        rho_s = pm.HalfNormal("rho_s", sigma=0.5)
        alpha_m = pm.HalfNormal("alpha_m", sigma=20.0)
        alpha_s = pm.HalfNormal("alpha_s", sigma=10.0)

        rho_d_m = pm.InverseGamma("rho_d_m", alpha=2.0, beta=0.5)
        rho_d_s = pm.HalfNormal("rho_d_s", sigma=0.5)
        alpha_d_m = pm.HalfNormal("alpha_d_m", sigma=20.0)
        alpha_d_s = pm.HalfNormal("alpha_d_s", sigma=10.0)

        mu_R = pm.Uniform("mu_R", lower=0.5, upper=2.0)
        tau_R = pm.Uniform("tau_R", lower=1.0, upper=2.0)
        mu_C = pm.Uniform("mu_C", lower=0.5, upper=2.0)
        tau_C = pm.Uniform("tau_C", lower=1.0, upper=2.0)
        mu_muWK2 = pm.Uniform("mu_muWK2", lower=60.0, upper=100.0)
        tau_muWK2 = pm.Truncated("tau_muWK2", pm.Flat.dist(), lower=20.0)

        rho_tilde = pm.Normal("rho_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_tilde = pm.Normal("alpha_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        rho_d_tilde = pm.Normal("rho_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        alpha_d_tilde = pm.Normal("alpha_d_tilde", mu=0.0, sigma=1.0, shape=data.Ns)
        R_tilde = pm.HalfNormal("R_tilde", sigma=1.0, shape=data.Ns)
        C_tilde = pm.HalfNormal("C_tilde", sigma=1.0, shape=data.Ns)
        mu_wk2_tilde = pm.HalfNormal("mu_wk2_tilde", sigma=1.0, shape=data.Ns)

        rho = pm.Deterministic("rho", pt.exp(pt.log(rho_m) + rho_s * rho_tilde))
        alpha = pm.Deterministic("alpha", pt.exp(pt.log(alpha_m) + alpha_s * alpha_tilde))
        rho_d = pm.Deterministic("rho_d", pt.exp(pt.log(rho_d_m) + rho_d_s * rho_d_tilde))
        alpha_d = pm.Deterministic(
            "alpha_d", pt.exp(pt.log(alpha_d_m) + alpha_d_s * alpha_d_tilde)
        )
        R = pm.Deterministic("R", mu_R + tau_R * R_tilde)
        C = pm.Deterministic("C", mu_C + tau_C * C_tilde)
        mu_wk2 = pm.Deterministic("mu_wk2", mu_muWK2 + tau_muWK2 * mu_wk2_tilde)

        _add_population_fitc_likelihoods(
            pm=pm,
            pt=pt,
            data=data,
            inducing=inducing,
            rho=rho,
            alpha=alpha,
            sigmaP=sigmaP,
            sigmaI=sigmaI,
            rho_d=rho_d,
            alpha_d=alpha_d,
            R=R,
            C=C,
            mu_wk2=mu_wk2,
            jitter=jitter,
            diag_jitter=diag_jitter,
            delta_multiplier=2.0 if mirror_stan_double_delta else 1.0,
            stan_cholesky_logdet=stan_cholesky_logdet,
        )

    return model


def _require_pymc():
    try:
        import pymc as pm
        import pytensor.tensor as pt
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PyMC model builders require pymc and pytensor. Install the Python "
            "dependencies from python/requirements.txt to build or sample models."
        ) from exc
    return pm, pt


def _add_population_likelihoods(
    pm,
    pt,
    data: WK2PopulationData,
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    mu_wk2,
    jitter: float,
    delta_multiplier: float = 1.0,
) -> None:
    """Vectorized dense population likelihood.

    Builds a single ``(Ns, n, n)`` physics-informed covariance, takes one
    batched Cholesky, and evaluates one batched ``MvNormal`` over all subjects.
    This is mathematically identical to looping per subject and summing the
    log densities -- ``rho``/``alpha``/``R``/``C`` vary along the batch axis and
    ``rho_d``/``alpha_d`` may be scalar (common delta) or per-subject (shared
    delta).
    """

    n = data.nP + data.nI
    mu = _wk2_mean_batched_pt(pt, mu_wk2, R, data.nP, data.nI)
    K = _wk2_cov_delta_batched_pt(
        pt,
        data.tP,
        data.tI,
        rho,
        alpha,
        sigmaP,
        sigmaI,
        rho_d,
        alpha_d,
        R,
        C,
        delta_multiplier=delta_multiplier,
    )
    if jitter:
        K = K + float(jitter) * pt.eye(n)[None, :, :]
    chol = pt.linalg.cholesky(K)
    pm.MvNormal("y", mu=mu, chol=chol, observed=data.y)


def _add_population_exact_fast_likelihoods(
    pm,
    pt,
    data: WK2PopulationData,
    caches: Sequence[WK2TimeDiffCache],
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    mu_wk2,
    jitter: float,
    delta_multiplier: float = 1.0,
) -> None:
    for subject_index in range(data.Ns):
        rho_s = rho[subject_index] if getattr(rho, "ndim", 0) != 0 else rho
        alpha_s = alpha[subject_index] if getattr(alpha, "ndim", 0) != 0 else alpha
        rho_d_s = rho_d[subject_index] if getattr(rho_d, "ndim", 0) != 0 else rho_d
        alpha_d_s = alpha_d[subject_index] if getattr(alpha_d, "ndim", 0) != 0 else alpha_d

        mu = _wk2_mean_pt(pt, mu_wk2[subject_index], R[subject_index], data.nP, data.nI)
        K = _wk2_cov_delta_from_cache_pt(
            pt,
            caches[subject_index],
            rho_s,
            alpha_s,
            sigmaP,
            sigmaI,
            rho_d_s,
            alpha_d_s,
            R[subject_index],
            C[subject_index],
            delta_multiplier=delta_multiplier,
        )
        logp = _mvn_cholesky_logp_pt(
            pt,
            y=data.y[subject_index],
            mu=mu,
            K=K,
            jitter=jitter,
        )
        pm.Potential(f"y_exact_{subject_index + 1}", logp)


def _add_population_fitc_likelihoods(
    pm,
    pt,
    data: WK2PopulationData,
    inducing: Sequence[WK2InducingPoints],
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    mu_wk2,
    jitter: float,
    diag_jitter: float,
    delta_multiplier: float = 1.0,
    stan_cholesky_logdet: bool = False,
) -> None:
    for subject_index in range(data.Ns):
        rho_s = rho[subject_index] if getattr(rho, "ndim", 0) != 0 else rho
        alpha_s = alpha[subject_index] if getattr(alpha, "ndim", 0) != 0 else alpha
        rho_d_s = rho_d[subject_index] if getattr(rho_d, "ndim", 0) != 0 else rho_d
        alpha_d_s = alpha_d[subject_index] if getattr(alpha_d, "ndim", 0) != 0 else alpha_d
        subject_inducing = inducing[subject_index]

        mu = _wk2_mean_pt(pt, mu_wk2[subject_index], R[subject_index], data.nP, data.nI)
        K_fu = _wk2_cross_cov_delta_pt(
            pt,
            data.tP[subject_index],
            data.tI[subject_index],
            subject_inducing.zP,
            subject_inducing.zI,
            rho_s,
            alpha_s,
            rho_d_s,
            alpha_d_s,
            R[subject_index],
            C[subject_index],
            delta_multiplier=delta_multiplier,
        )
        K_uu = _wk2_cov_delta_pt(
            pt,
            subject_inducing.zP,
            subject_inducing.zI,
            rho_s,
            alpha_s,
            0.0,
            0.0,
            rho_d_s,
            alpha_d_s,
            R[subject_index],
            C[subject_index],
            delta_multiplier=delta_multiplier,
        )
        K_ff_diag = _wk2_latent_diag_delta_pt(
            pt,
            data.tP[subject_index],
            data.tI[subject_index],
            rho_s,
            alpha_s,
            rho_d_s,
            alpha_d_s,
            R[subject_index],
            C[subject_index],
            delta_multiplier=delta_multiplier,
        )
        noise_diag = pt.concatenate(
            [
                pt.ones(data.nP) * sigmaP**2,
                pt.ones(data.nI) * sigmaI**2,
            ]
        )
        logp = _fitc_logp_pt(
            pt=pt,
            y=data.y[subject_index],
            mu=mu,
            K_fu=K_fu,
            K_uu=K_uu,
            K_ff_diag=K_ff_diag,
            noise_diag=noise_diag,
            m=subject_inducing.mP + subject_inducing.mI,
            jitter=jitter,
            diag_jitter=diag_jitter,
            stan_cholesky_logdet=stan_cholesky_logdet,
        )
        pm.Potential(f"y_fitc_{subject_index + 1}", logp)


def _validate_population_inducing(
    data: WK2PopulationData,
    inducing: Sequence[WK2InducingPoints],
) -> None:
    if len(inducing) != data.Ns:
        raise ValueError("inducing must contain one WK2InducingPoints object per subject")


def _wk2_mean_pt(pt, mu_wk2, R, nP: int, nI: int):
    return pt.concatenate(
        [
            pt.ones(nP) * mu_wk2,
            pt.ones(nI) * (mu_wk2 / R),
        ]
    )


def _wk2_mean_batched_pt(pt, mu_wk2, R, nP: int, nI: int):
    """Batched mean: ``(Ns, nP + nI)`` from per-subject ``mu_wk2`` and ``R``."""

    muP = mu_wk2[:, None] * pt.ones((1, nP))
    muI = (mu_wk2 / R)[:, None] * pt.ones((1, nI))
    return pt.concatenate([muP, muI], axis=1)


def _col3(pt, param, Ns: int):
    """Reshape a scalar or ``(Ns,)`` parameter to a ``(Ns, 1, 1)`` tensor.

    Scalars (the common-delta ``rho_d``/``alpha_d``) broadcast to every subject;
    ``(Ns,)`` vectors (everything else) get two trailing axes for broadcasting
    against the ``(Ns, ., .)`` covariance blocks.
    """

    p = pt.as_tensor_variable(param)
    if p.ndim == 0:
        return p * pt.ones((Ns, 1, 1))
    return p[:, None, None]


def _wk2_cov_delta_batched_pt(
    pt,
    tP,
    tI,
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    delta_multiplier: float = 1.0,
):
    """Batched WK2 PI covariance ``(Ns, n, n)`` with pressure discrepancy.

    Reproduces :func:`_wk2_cov_delta_pt` for every subject at once. ``tP``/``tI``
    are ``(Ns, .)`` constant time grids; ``rho``/``alpha``/``R``/``C`` are
    ``(Ns,)`` and ``rho_d``/``alpha_d`` are scalar or ``(Ns,)``.
    """

    tP_arr = np.asarray(tP, dtype=float)
    tI_arr = np.asarray(tI, dtype=float)
    Ns, nP = tP_arr.shape
    nI = tI_arr.shape[1]
    tP_t = pt.as_tensor_variable(tP_arr)  # (Ns, nP)
    tI_t = pt.as_tensor_variable(tI_arr)  # (Ns, nI)

    rho_b = _col3(pt, rho, Ns)
    C_b = _col3(pt, C, Ns)
    a2 = _col3(pt, alpha, Ns) ** 2
    rho2 = rho_b**2
    rho4 = rho2**2
    R_inv = 1.0 / _col3(pt, R, Ns)
    R_inv2 = R_inv**2
    C2 = C_b**2
    ad2 = _col3(pt, alpha_d, Ns) ** 2
    rho_d2 = _col3(pt, rho_d, Ns) ** 2

    eye_P = pt.eye(nP)[None, :, :]
    eye_I = pt.eye(nI)[None, :, :]

    dt_pp = tP_t[:, :, None] - tP_t[:, None, :]  # (Ns, nP, nP)
    Kpp = (
        a2 * pt.exp(-(dt_pp**2) / rho2)
        + sigmaP**2 * eye_P
        + float(delta_multiplier) * ad2 * pt.exp(-(dt_pp**2) / rho_d2)
    )

    dt_pi = tP_t[:, :, None] - tI_t[:, None, :]  # (Ns, nP, nI)
    exp_pi = pt.exp(-(dt_pi**2) / rho2)
    Kpi = a2 * (R_inv * exp_pi + 2.0 * C_b * dt_pi / rho2 * exp_pi)

    dt_ii = tI_t[:, :, None] - tI_t[:, None, :]  # (Ns, nI, nI)
    exp_ii = pt.exp(-(dt_ii**2) / rho2)
    Kii = (
        a2 * (R_inv2 * exp_ii + C2 * (2.0 / rho2 * exp_ii - 4.0 * dt_ii**2 / rho4 * exp_ii))
        + sigmaI**2 * eye_I
    )

    top = pt.concatenate([Kpp, Kpi], axis=2)  # (Ns, nP, n)
    bottom = pt.concatenate([pt.transpose(Kpi, (0, 2, 1)), Kii], axis=2)  # (Ns, nI, n)
    return pt.concatenate([top, bottom], axis=1)  # (Ns, n, n)


def _wk2_cov_nodelta_pt(pt, tP, tI, rho, alpha, sigmaP, sigmaI, R, C):
    tP = pt.as_tensor_variable(np.asarray(tP, dtype=float))
    tI = pt.as_tensor_variable(np.asarray(tI, dtype=float))
    alpha2 = alpha**2
    rho2 = rho**2
    rho4 = rho2**2
    R_inv = 1.0 / R
    R_inv2 = R_inv**2
    C2 = C**2

    dt_pp = tP[:, None] - tP[None, :]
    Kpp = alpha2 * pt.exp(-(dt_pp**2) / rho2) + sigmaP**2 * pt.eye(tP.shape[0])

    dt_pi = tP[:, None] - tI[None, :]
    exp_pi = pt.exp(-(dt_pi**2) / rho2)
    Kpi = alpha2 * (R_inv * exp_pi + 2.0 * C * dt_pi / rho2 * exp_pi)

    dt_ii = tI[:, None] - tI[None, :]
    exp_ii = pt.exp(-(dt_ii**2) / rho2)
    Kii = alpha2 * (
        R_inv2 * exp_ii
        + C2 * (2.0 / rho2 * exp_ii - 4.0 * dt_ii**2 / rho4 * exp_ii)
    ) + sigmaI**2 * pt.eye(tI.shape[0])

    return pt.concatenate(
        [
            pt.concatenate([Kpp, Kpi], axis=1),
            pt.concatenate([Kpi.T, Kii], axis=1),
        ],
        axis=0,
    )


def _wk2_cov_nodelta_from_cache_pt(
    pt,
    cache: WK2TimeDiffCache,
    rho,
    alpha,
    sigmaP,
    sigmaI,
    R,
    C,
):
    dPP2 = pt.as_tensor_variable(cache.dPP2)
    dPI = pt.as_tensor_variable(cache.dPI)
    dPI2 = pt.as_tensor_variable(cache.dPI2)
    dII2 = pt.as_tensor_variable(cache.dII2)

    alpha2 = alpha**2
    rho2 = rho**2
    rho4 = rho2**2
    R_inv = 1.0 / R
    R_inv2 = R_inv**2
    C2 = C**2

    Kpp = alpha2 * pt.exp(-dPP2 / rho2) + sigmaP**2 * pt.eye(cache.nP)

    exp_pi = pt.exp(-dPI2 / rho2)
    Kpi = alpha2 * (R_inv * exp_pi + 2.0 * C * dPI / rho2 * exp_pi)

    exp_ii = pt.exp(-dII2 / rho2)
    Kii = alpha2 * (
        R_inv2 * exp_ii + C2 * (2.0 / rho2 * exp_ii - 4.0 * dII2 / rho4 * exp_ii)
    ) + sigmaI**2 * pt.eye(cache.nI)

    return pt.concatenate(
        [
            pt.concatenate([Kpp, Kpi], axis=1),
            pt.concatenate([Kpi.T, Kii], axis=1),
        ],
        axis=0,
    )


def _wk2_cov_delta_pt(
    pt,
    tP,
    tI,
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    delta_multiplier: float = 1.0,
):
    tP_tensor = pt.as_tensor_variable(np.asarray(tP, dtype=float))
    K = _wk2_cov_nodelta_pt(pt, tP, tI, rho, alpha, sigmaP, sigmaI, R, C)
    dt_pp = tP_tensor[:, None] - tP_tensor[None, :]
    K_delta = float(delta_multiplier) * alpha_d**2 * pt.exp(-(dt_pp**2) / rho_d**2)
    nP = int(np.asarray(tP).size)
    # Add the pressure-discrepancy block in place instead of slicing the
    # assembled matrix apart and re-concatenating it.
    return pt.set_subtensor(K[:nP, :nP], K[:nP, :nP] + K_delta)


def _wk2_cov_delta_from_cache_pt(
    pt,
    cache: WK2TimeDiffCache,
    rho,
    alpha,
    sigmaP,
    sigmaI,
    rho_d,
    alpha_d,
    R,
    C,
    delta_multiplier: float = 1.0,
):
    K = _wk2_cov_nodelta_from_cache_pt(pt, cache, rho, alpha, sigmaP, sigmaI, R, C)
    dPP2 = pt.as_tensor_variable(cache.dPP2)
    K_delta = float(delta_multiplier) * alpha_d**2 * pt.exp(-dPP2 / rho_d**2)
    top_left = K[: cache.nP, : cache.nP] + K_delta
    top_right = K[: cache.nP, cache.nP :]
    bottom_left = K[cache.nP :, : cache.nP]
    bottom_right = K[cache.nP :, cache.nP :]
    return pt.concatenate(
        [
            pt.concatenate([top_left, top_right], axis=1),
            pt.concatenate([bottom_left, bottom_right], axis=1),
        ],
        axis=0,
    )


def _wk2_cross_cov_nodelta_pt(pt, tP, tI, zP, zI, rho, alpha, R, C):
    tP = pt.as_tensor_variable(np.asarray(tP, dtype=float))
    tI = pt.as_tensor_variable(np.asarray(tI, dtype=float))
    zP = pt.as_tensor_variable(np.asarray(zP, dtype=float))
    zI = pt.as_tensor_variable(np.asarray(zI, dtype=float))

    Kpp = _k_pp_pt(pt, tP, zP, rho, alpha)
    Kpi = _k_pi_pt(pt, tP, zI, rho, alpha, R, C)
    Kip = _k_ip_pt(pt, tI, zP, rho, alpha, R, C)
    Kii = _k_ii_pt(pt, tI, zI, rho, alpha, R, C)
    return pt.concatenate(
        [
            pt.concatenate([Kpp, Kpi], axis=1),
            pt.concatenate([Kip, Kii], axis=1),
        ],
        axis=0,
    )


def _wk2_cross_cov_delta_pt(
    pt,
    tP,
    tI,
    zP,
    zI,
    rho,
    alpha,
    rho_d,
    alpha_d,
    R,
    C,
    delta_multiplier: float = 1.0,
):
    tP_tensor = pt.as_tensor_variable(np.asarray(tP, dtype=float))
    zP_tensor = pt.as_tensor_variable(np.asarray(zP, dtype=float))
    K = _wk2_cross_cov_nodelta_pt(pt, tP, tI, zP, zI, rho, alpha, R, C)
    dt_pp = tP_tensor[:, None] - zP_tensor[None, :]
    K_delta = float(delta_multiplier) * alpha_d**2 * pt.exp(-(dt_pp**2) / rho_d**2)
    nP = int(np.asarray(tP).size)
    mP = int(np.asarray(zP).size)
    # Add the pressure-discrepancy block in place (see _wk2_cov_delta_pt).
    return pt.set_subtensor(K[:nP, :mP], K[:nP, :mP] + K_delta)


def _wk2_latent_diag_nodelta_pt(pt, tP, tI, rho, alpha, R, C):
    nP = int(np.asarray(tP).size)
    nI = int(np.asarray(tI).size)
    alpha2 = alpha**2
    flow_diag = alpha2 * (R**-2 + C**2 * 2.0 / rho**2)
    return pt.concatenate([pt.ones(nP) * alpha2, pt.ones(nI) * flow_diag])


def _wk2_latent_diag_delta_pt(
    pt,
    tP,
    tI,
    rho,
    alpha,
    rho_d,
    alpha_d,
    R,
    C,
    delta_multiplier: float = 1.0,
):
    diag = _wk2_latent_diag_nodelta_pt(pt, tP, tI, rho, alpha, R, C)
    nP = int(np.asarray(tP).size)
    return pt.concatenate(
        [
            diag[:nP] + float(delta_multiplier) * alpha_d**2,
            diag[nP:],
        ]
    )


def _fitc_logp_pt(
    pt,
    y,
    mu,
    K_fu,
    K_uu,
    K_ff_diag,
    noise_diag,
    m: int,
    jitter: float,
    diag_jitter: float,
    stan_cholesky_logdet: bool,
):
    y_arr = np.asarray(y, dtype=float)
    n = int(y_arr.size)
    y = pt.as_tensor_variable(y_arr)

    K_uu_jittered = K_uu + float(jitter) * pt.eye(m)
    L_uu = pt.linalg.cholesky(K_uu_jittered)
    A = pt.linalg.solve_triangular(L_uu, K_fu.T, lower=True)
    q_diag = pt.sum(A * A, axis=0)
    lambda_diag = K_ff_diag - q_diag + noise_diag + float(diag_jitter)
    lambda_inv = 1.0 / lambda_diag

    B = pt.eye(m) + (A * lambda_inv[None, :]) @ A.T
    L_b = pt.linalg.cholesky(B + float(jitter) * pt.eye(m))

    r = y - mu
    r_l = lambda_inv * r
    c = pt.linalg.solve_triangular(L_b, A @ r_l, lower=True)

    log_pi = -0.5 * n * np.log(2.0 * np.pi)
    log_det_lambda = -0.5 * pt.sum(pt.log(lambda_diag))
    log_det_b = -pt.sum(pt.log(pt.diagonal(L_b)))
    if stan_cholesky_logdet:
        log_det_b *= 0.5
    quad = -0.5 * (pt.dot(r, r_l) - pt.dot(c, c))
    return log_pi + log_det_lambda + log_det_b + quad


def _mvn_cholesky_logp_pt(pt, y, mu, K, jitter: float = 0.0):
    y_arr = np.asarray(y, dtype=float)
    n = int(y_arr.size)
    y = pt.as_tensor_variable(y_arr)
    if jitter:
        K = K + float(jitter) * pt.eye(n)
    chol = pt.linalg.cholesky(K)
    centered = y - mu
    solved = pt.linalg.solve_triangular(chol, centered, lower=True)
    return (
        -0.5 * n * np.log(2.0 * np.pi)
        - pt.sum(pt.log(pt.diagonal(chol)))
        - 0.5 * pt.dot(solved, solved)
    )


def _k_pp_pt(pt, x, z, rho, alpha):
    dt = x[:, None] - z[None, :]
    return alpha**2 * pt.exp(-(dt**2) / rho**2)


def _k_pi_pt(pt, tP, zI, rho, alpha, R, C):
    dt = tP[:, None] - zI[None, :]
    exp_term = pt.exp(-(dt**2) / rho**2)
    return alpha**2 * ((1.0 / R) * exp_term + 2.0 * C * dt / rho**2 * exp_term)


def _k_ip_pt(pt, tI, zP, rho, alpha, R, C):
    dt = tI[:, None] - zP[None, :]
    exp_term = pt.exp(-(dt**2) / rho**2)
    return alpha**2 * ((1.0 / R) * exp_term - 2.0 * C * dt / rho**2 * exp_term)


def _k_ii_pt(pt, tI, zI, rho, alpha, R, C):
    dt = tI[:, None] - zI[None, :]
    exp_term = pt.exp(-(dt**2) / rho**2)
    return alpha**2 * (
        R**-2 * exp_term + C**2 * (2.0 / rho**2 * exp_term - 4.0 * dt**2 / rho**4 * exp_term)
    )
