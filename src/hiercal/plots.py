"""Matplotlib versions of the ggplot figures of the paper's original R code, used for the notebooks' other figures."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

METHODS = ["no-without", "no-with", "yes/common", "yes/shared"]
COLORS = {
    "no-without": "magenta",
    "no-with": "firebrick",
    "yes/common": "#104E8B",  # R's dodgerblue4
    "yes/shared": "forestgreen",
}


def label(method: str, var: str = "t") -> str:
    """Legend label such as ``yes/shared δ(t)``."""

    return rf"{method} $\delta({var})$"


def method_legend(fig, methods=METHODS, var="t", extra=(), ncol=None, kind="line"):
    """Shared legend below the panels; ``extra`` adds (handle, label) pairs."""

    if kind == "patch":
        handles = [Patch(facecolor=COLORS[m], alpha=0.35, edgecolor=COLORS[m]) for m in methods]
    else:
        handles = [Line2D([], [], color=COLORS[m], lw=2) for m in methods]
    labels = [label(m, var) for m in methods]
    for handle, text in extra:
        handles.append(handle)
        labels.append(text)
    fig.legend(handles, labels, loc="lower center", ncol=ncol or len(labels), frameon=False)


def ci_grid(cis, params, ids, truth=None, xlim=None, var="t", panel_title="ID = {}"):
    """95% intervals as horizontal bars, one panel per (parameter, ID).

    ``cis[(param, id)][method]`` is ``(lower, upper)``; ``truth[(param, id)]``
    adds a dashed reference line.
    """

    fig, axes = plt.subplots(len(params), len(ids), figsize=(2.3 * len(ids), 1.7 * len(params) + 0.9),
                             sharex=True, squeeze=False)
    for r, param in enumerate(params):
        for c, i in enumerate(ids):
            ax = axes[r, c]
            for k, m in enumerate(METHODS[::-1]):
                lo, up = cis[(param, i)][m]
                ax.errorbar((lo + up) / 2, k, xerr=[[(up - lo) / 2]], fmt="none", ecolor=COLORS[m],
                            elinewidth=2.2, capsize=4, capthick=1.5)
            if truth is not None:
                ax.axvline(truth[(param, i)], color="black", ls="--", lw=1)
            ax.set_yticks([])
            ax.set_ylim(-0.7, len(METHODS) - 0.3)
            if xlim is not None:
                ax.set_xlim(*xlim)
            if r == 0:
                ax.set_title(panel_title.format(i), fontsize=10)
            if c == len(ids) - 1 and len(params) > 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(param, rotation=0, labelpad=12, fontsize=11)
    method_legend(fig, var=var)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def ci_by_id(lower, upper, truth, ids, ylabel="u", var="x", note="95% CIs"):
    """Vertical 95% intervals for every ID (dodged per method) with the truth as a dot.

    ``lower[method]`` and ``upper[method]`` are arrays over ``ids``.
    """

    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(ids))
    for k, m in enumerate(METHODS):
        offset = (k - 1.5) * 0.14
        lo, up = np.asarray(lower[m]), np.asarray(upper[m])
        ax.errorbar(x + offset, (lo + up) / 2, yerr=(up - lo) / 2, fmt="none", ecolor=COLORS[m],
                    elinewidth=2, capsize=3)
    ax.scatter(x, truth, color="black", s=14, zorder=3)
    step = max(1, len(ids) // 10)
    ax.set_xticks(x[::step], [str(i) for i in ids][::step])
    ax.set_xlabel("ID")
    ax.set_ylabel(ylabel, fontsize=14)
    if note:
        ax.text(0.02, 0.95, note, transform=ax.transAxes, va="top", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    method_legend(fig, var=var)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def violin_grid(samples, truth=None, ylabel="u", var="t", methods=METHODS):
    """Posterior violins per ID, one panel per method (``facet_wrap(sharing)``).

    ``samples[method]`` is a list with one array of draws per ID.
    """

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, methods):
        data = samples[m]
        pos = np.arange(1, len(data) + 1)
        parts = ax.violinplot(data, positions=pos, widths=0.8, showextrema=False, bw_method="silverman")
        for body in parts["bodies"]:
            body.set_facecolor("none")
            body.set_edgecolor(COLORS[m])
            body.set_linewidth(1.2)
            body.set_alpha(1)
        if truth is not None:
            ax.scatter(pos, truth, color="black", s=12, zorder=3, label="true")
        ax.set_title(label(m, var), fontsize=11)
        ax.set_xticks(pos, [str(i) for i in pos])
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("ID")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=14)
    fig.tight_layout()
    return fig


def prediction_grid(panels, preds, nrows, ylabel, xlabel="time (sec)", var="t", vline=None,
                    true_style="--", test_label="test"):
    """Posterior predictive mean and 95% band per ID and method.

    ``panels`` is a list of dicts with ``title``, ``obs`` (x, y) and optionally
    ``true`` (x, y) or ``test`` (x, y); ``preds[method][p]`` is a dict with
    ``x``, ``mean``, ``lower`` and ``upper`` for panel ``p``.
    """

    ncols = int(np.ceil(len(panels) / nrows))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.7 * ncols, 2.5 * nrows + 0.8), sharex=True,
                             sharey=True, squeeze=False)
    for p, (ax, panel) in enumerate(zip(axes.flat, panels)):
        for m in METHODS:
            pr = preds[m][p]
            ax.fill_between(pr["x"], pr["lower"], pr["upper"], color=COLORS[m], alpha=0.25, lw=0)
            ax.plot(pr["x"], pr["mean"], color=COLORS[m], lw=1.4)
        if "true" in panel:
            ax.plot(*panel["true"], color="black", ls=true_style, lw=1)
        if "test" in panel:
            ax.scatter(*panel["test"], marker="^", facecolor="none", edgecolor="black", s=16, zorder=3)
        ax.scatter(*panel["obs"], color="black", s=8, zorder=3)
        if vline is not None:
            ax.axvline(vline, color="grey", ls="--", lw=1)
        ax.set_title(panel["title"], fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    extra = [(Line2D([], [], color="black", ls="", marker="o", ms=3), "observed")]
    if any("true" in p for p in panels):
        extra.append((Line2D([], [], color="black", ls=true_style, lw=1), "true"))
    if any("test" in p for p in panels):
        extra.append((Line2D([], [], color="black", ls="", marker="^", mfc="none", ms=5), test_label))
    method_legend(fig, var=var, extra=extra, kind="patch", ncol=4 + len(extra))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def boxplots(ax, values, methods, ylabel, var="x"):
    """One box per method, outlined in the method's colour (``geom_boxplot``)."""

    parts = ax.boxplot([values[m] for m in methods], widths=0.6)
    for k, m in enumerate(methods):
        for key, n in [("boxes", 1), ("medians", 1), ("whiskers", 2), ("caps", 2), ("fliers", 1)]:
            for artist in parts[key][k * n:(k + 1) * n]:
                artist.set_color(COLORS[m])
                if key == "fliers":
                    artist.set_markeredgecolor(COLORS[m])
    ax.set_xticks(range(1, len(methods) + 1), [label(m, var) for m in methods], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def pit_grid(pit_values, methods=METHODS, var="x", bins=10):
    """PIT histograms, one panel per method; the dashed line is a flat histogram."""

    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.8), sharey=True)
    for ax, m in zip(axes, methods):
        values = np.asarray(pit_values[m])
        ax.hist(values, bins=bins, range=(0, 1), color=COLORS[m], alpha=0.5, edgecolor=COLORS[m])
        ax.axhline(len(values) / bins, color="black", ls="--", lw=1)
        ax.set_title(label(m, var), fontsize=10)
        ax.set_xlabel("PIT")
    axes[0].set_ylabel("individuals")
    fig.tight_layout()
    return fig


def trace_plot(fit, names, ncols=4):
    """Trace of each named draw column per chain (like ``rstan::stan_trace``)."""

    draws = fit.draws(concat_chains=False)
    columns = list(fit.column_names)
    ncols = min(ncols, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 1.9 * nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        j = columns.index(name)
        for chain in range(draws.shape[1]):
            ax.plot(draws[:, chain, j], lw=0.3, alpha=0.8)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig
