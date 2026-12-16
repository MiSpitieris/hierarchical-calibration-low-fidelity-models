"""Evaluation of posterior and posterior predictive draws.

Predictions are scored with the continuous ranked probability score of a
distribution F at a value y, ``CRPS(F, y) = E|X - y| - E|X - X'| / 2`` for
independent X, X' ~ F: a strictly proper scoring rule in the units of y (lower
is better) that rewards distributions that are sharp and centred on y at the
same time. ``nlpd`` gives the log score of a normal approximation to the
predictive distribution, and ``pi_coverage`` the coverage of its prediction
intervals; the ``_noisy`` versions score a new noisy observation of a known
curve, with the expectation over the noise computed exactly.

Parameters of the misspecified low-fidelity model are judged by the coverage
and width of their posterior intervals (``calibration``) instead: their
posteriors are not expected to be centred on the physical values, only to
contain them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr


def _spread(draws: np.ndarray) -> np.ndarray:
    # E|X - X'| averaged over pairs of distinct draws (the "fair" estimator),
    # from sorted draws: sum_{i,j} |x_i - x_j| = 2 sum_k (2k - m - 1) x_(k)
    x = np.sort(draws, axis=0)
    m = x.shape[0]
    w = (2 * np.arange(1, m + 1) - m - 1).reshape((m,) + (1,) * (x.ndim - 1))
    return 2 * np.sum(w * x, axis=0) / (m * (m - 1))


def crps(draws, y):
    """CRPS of the distribution given by ``draws`` (first axis) at the value(s) ``y``."""

    draws = np.asarray(draws, dtype=float)
    return np.mean(np.abs(draws - y), axis=0) - 0.5 * _spread(draws)


def crps_noisy(draws, truth, sigma):
    """Expected CRPS of ``draws`` for a new observation ``truth + N(0, sigma^2)``.

    The expectation over the observation noise is exact:
    ``E|a + sigma Z| = sigma sqrt(2/pi) exp(-a^2 / (2 sigma^2)) + a (2 Phi(a / sigma) - 1)``,
    so no test noise is simulated.
    """

    draws = np.asarray(draws, dtype=float)
    a = draws - truth
    e_abs = sigma * np.sqrt(2 / np.pi) * np.exp(-0.5 * (a / sigma) ** 2) + a * (2 * ndtr(a / sigma) - 1)
    return np.mean(e_abs, axis=0) - 0.5 * _spread(draws)


def pit(draws, y):
    """Probability integral transform: the share of ``draws`` below ``y``."""

    return np.mean(np.asarray(draws) < y, axis=0)


LEVELS = (0.5, 0.8, 0.95)


def interval(draws, level=0.95):
    """Central posterior interval (lower, upper) at ``level``, along the first axis."""

    a = (1 - level) / 2
    return np.quantile(np.asarray(draws, dtype=float), [a, 1 - a], axis=0)


def covers(draws, truth, level=0.95):
    """Whether the central interval at ``level`` contains ``truth``, per column."""

    lower, upper = interval(draws, level)
    return (lower <= truth) & (truth <= upper)


def nlpd(draws, y):
    """Negative log predictive density of ``y`` (the log score, in nats; lower is better) under the normal
    distribution with the mean and variance of ``draws`` along the first axis."""

    draws = np.asarray(draws, dtype=float)
    mean, var = draws.mean(axis=0), draws.var(axis=0, ddof=1)
    return 0.5 * np.log(2 * np.pi * var) + (y - mean) ** 2 / (2 * var)


def nlpd_noisy(draws, truth, sigma):
    """Expected ``nlpd`` of ``draws`` for a new observation ``truth + N(0, sigma^2)``. Exact, since
    ``E(y - m)^2 = (truth - m)^2 + sigma^2``."""

    draws = np.asarray(draws, dtype=float)
    mean, var = draws.mean(axis=0), draws.var(axis=0, ddof=1)
    return 0.5 * np.log(2 * np.pi * var) + ((truth - mean) ** 2 + sigma ** 2) / (2 * var)


def pi_coverage(draws, y, level=0.95):
    """1 where ``y`` lies in the central prediction interval of ``draws`` at ``level``, else 0, per column."""

    return covers(draws, y, level).astype(float)


def pi_coverage_noisy(draws, truth, sigma, level=0.95):
    """Probability that a new observation ``truth + N(0, sigma^2)`` lies in the central prediction interval of
    ``draws`` at ``level``, per column (the expected coverage, exact)."""

    lower, upper = interval(draws, level)
    return ndtr((upper - truth) / sigma) - ndtr((lower - truth) / sigma)


def calibration(draws, truths, levels=LEVELS):
    """Coverage and sharpness of posterior intervals for parameters with known values.

    ``draws[method][param]`` holds posterior draws (draws x individuals) and
    ``truths[param]`` the true values. Returns two tables by method: the share of
    individuals whose central intervals contain the truth at each level (per
    parameter, pooled over the parameters, and for all parameters at once at 95%),
    and the mean 95% width with the rank correlation between posterior medians
    and true values (does the posterior tell the individuals apart?).
    """

    from scipy.stats import spearmanr

    params = list(truths)
    coverage, sharpness = {}, {}
    for m, by_param in draws.items():
        row = {}
        for p in params:
            for level in levels:
                row[(p, f"{level:.0%}")] = covers(by_param[p], truths[p], level).mean()
        if len(params) > 1:
            for level in levels:
                row[("pooled", f"{level:.0%}")] = np.mean([covers(by_param[p], truths[p], level) for p in params])
            row[("all at once", "95%")] = np.mean(np.all([covers(by_param[p], truths[p]) for p in params], axis=0))
        coverage[m] = row
        sharpness[m] = {}
        for p in params:
            lower, upper = interval(by_param[p])
            sharpness[m][(p, "95% width")] = np.mean(upper - lower)
            sharpness[m][(p, "rank corr.")] = spearmanr(np.median(by_param[p], axis=0), truths[p])[0]
    return pd.DataFrame(coverage).T, pd.DataFrame(sharpness).T


def summary(scores: pd.DataFrame, reference: str = "no-with", individuals: bool = True):
    """Scores by individual (rows) and model (columns), with their mean and the
    skill score ``1 - mean / mean(reference)``.

    Returns the table and a line counting, for each model, the individuals that
    score better (lower) than the reference model.
    """

    table = scores.copy() if individuals else scores.iloc[:0].copy()
    mean = scores.mean()
    table.loc["mean"] = mean
    table.loc[f"skill vs {reference}"] = 1 - mean / mean[reference]
    better = ", ".join(f"{m} {int((scores[m] < scores[reference]).sum())}/{len(scores)}"
                       for m in scores.columns if m != reference)
    return table, f"individuals with a lower score than {reference}: {better}"
