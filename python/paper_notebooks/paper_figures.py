"""The figures of the paper in one style.

Every figure is drawn at its printed size: 6.5 in wide (the text width) or 4.6 in for a narrow one, with 8 pt ticks
and legends and 9 pt labels, in Latin Modern Roman (the paper's typeface) and with Computer Modern mathematics. The
font comes from TinyTeX's OpenType files, converted once to TrueType in matplotlib's cache folder so that the PDFs
embed it validly (DejaVu if TinyTeX is missing). ``save`` writes each figure to
``python/paper_notebooks_optimized/figures/`` as pdf and png. ``plots.py`` draws the notebooks' other figures.

The four models keep their order and the hue families of the old figures. The model without discrepancy, the naive
baseline, is a neutral grey drawn dashed; the three models with discrepancy are orange, blue and aqua-green, which
stay distinguishable under colour-vision deficiency. Aqua-green has less than 3:1 contrast with white, so every figure
keeps a legend.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

METHODS = ["no-without", "no-with", "yes/common", "yes/shared"]
# the paper's names of the four models (the keys are the names the code uses)
NAMES = {"no-without": r"individual, no $\delta$", "no-with": "individual",
         "yes/common": r"hierarchical, common $\delta$", "yes/shared": r"hierarchical $\delta$"}
COLORS = {"no-without": "#52514e", "no-with": "#eb6834", "yes/common": "#2a78d6", "yes/shared": "#1baf7a"}
LINESTYLES = {"no-without": "--", "no-with": "-", "yes/common": "-", "yes/shared": "-"}
INK, INK2, GRID, EDGE, BAND = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#f0efec"
PHYSICS = "#2a78d6"  # the low-fidelity physical model, as in Figure 2
FULL, NARROW = 6.5, 4.6  # inches: the text width, and a narrow figure
FIGURES = Path(__file__).resolve().parents[1] / "paper_notebooks_optimized" / "figures"
_LATIN_MODERN = Path.home() / ".TinyTeX" / "texmf-dist" / "fonts" / "opentype" / "public" / "lm"


def _truetype(otf, folder):
    """A TrueType copy of the OpenType (CFF) font ``otf``, made once in ``folder``.

    matplotlib embeds fonts in PDFs as TrueType (``pdf.fonttype`` 42) but copies a CFF font file unchanged, which gives
    an invalid PDF that some readers reject. The copy has the same names and metrics; its cubic outlines are converted
    to quadratic ones to within 1/1000 em (the fontTools recipe ``Snippets/otf2ttf.py``).
    """

    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    ttf = Path(folder) / f"{otf.stem}.ttf"
    if ttf.exists():
        return ttf
    font = TTFont(str(otf))
    order, glyphs = font.getGlyphOrder(), font.getGlyphSet()
    glyf = font["glyf"] = newTable("glyf")
    font["loca"] = newTable("loca")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    del font["CFF "]
    glyf.compile(font)
    hmtx = font["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    maxp = font["maxp"] = newTable("maxp")
    maxp.tableVersion, maxp.maxZones = 0x00010000, 1
    for field in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                  "maxSizeOfInstructions"):
        setattr(maxp, field, 0)
    maxp.maxComponentElements = max(len(getattr(g, "components", [])) for g in glyf.glyphs.values())
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\000\001\000\000"
    Path(folder).mkdir(parents=True, exist_ok=True)
    tmp = ttf.with_suffix(f".{os.getpid()}.tmp")  # then renamed, so that notebooks run in parallel never read half a file
    font.save(str(tmp))
    os.replace(tmp, ttf)
    return ttf


def use():
    """Apply the paper's style to every later figure of the session."""

    logging.getLogger("fontTools").setLevel(logging.ERROR)  # it warns about the fonts' old timestamps when subsetting
    fonts = [_LATIN_MODERN / f"lmroman10-{w}.otf" for w in ("regular", "bold", "italic", "bolditalic")]
    if all(f.exists() for f in fonts):
        for f in fonts:
            font_manager.fontManager.addfont(str(_truetype(f, Path(mpl.get_cachedir()) / "latin_modern_ttf")))
        family = {"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"]}
    else:
        family = {"font.family": "sans-serif"}
    mpl.rcParams.update({
        **family, "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": EDGE, "ytick.color": EDGE, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 110,
        "savefig.dpi": 200, "lines.solid_capstyle": "butt",
    })


def save(fig, name, folder=FIGURES):
    """Write ``fig`` as ``<name>.pdf`` and ``<name>.png`` at its own size."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}")


def label(method):
    """The paper's name of a model, such as ``hierarchical δ`` for ``yes/shared``."""

    return NAMES[method]


def _handle(m, kind="line"):
    line = Line2D([], [], color=COLORS[m], ls=LINESTYLES[m], lw=1.6)
    if kind == "band":
        return (Patch(facecolor=COLORS[m], alpha=0.25, lw=0), line)
    if kind == "interval":
        return (Line2D([], [], color=COLORS[m], lw=0.9), Line2D([], [], color=COLORS[m], lw=3.2))
    return line


def legend(fig, methods=METHODS, kind="line", extra=(), ncol=None):
    """One legend below the panels, outside them; ``extra`` adds (handle, label) pairs."""

    handles = [_handle(m, kind) for m in methods] + [h for h, _ in extra]
    labels = [label(m) for m in methods] + [t for _, t in extra]
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol or len(labels), handlelength=2.2,
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, columnspacing=1.4)


def intervals(panels, ids, width=FULL, height=2.7):
    """50% (thick) and 95% (thin) posterior intervals for every individual, the models side by side, with the true
    value as a short black line across them.

    ``panels`` is a list of dicts with ``draws`` (method -> draws x individuals), ``truth`` (one value per
    individual), and ``title`` or ``ylabel``.
    """

    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), layout="constrained", squeeze=False)
    x = np.arange(len(ids))
    for ax, panel in zip(axes[0], panels):
        for k, m in enumerate(METHODS):
            d = np.asarray(panel["draws"][m])
            q = np.quantile(d, [0.025, 0.25, 0.75, 0.975], axis=0)
            xs = x + (k - 1.5) * 0.17
            ax.vlines(xs, q[0], q[3], color=COLORS[m], lw=0.9, zorder=2)
            ax.vlines(xs, q[1], q[2], color=COLORS[m], lw=3.2, zorder=3)
        ax.hlines(panel["truth"], x - 0.38, x + 0.38, color=INK, lw=1.1, zorder=4)
        ax.set_xticks(x, [str(i) for i in ids])
        ax.set_xlim(-0.6, len(ids) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("ID")
        if "title" in panel:
            ax.set_title(panel["title"])
        if "ylabel" in panel:
            ax.set_ylabel(panel["ylabel"])
    legend(fig, kind="interval", extra=[(Line2D([], [], color=INK, lw=1.1), "true value")])
    return fig


def violin_grid(samples, truth=None, ylabel="u", width=FULL, height=4.4):
    """Posterior densities of every individual, one panel per model in the paper's order.

    ``samples[method]`` is a list with one array of draws per individual; ``truth`` adds the true values.
    """

    fig, axes = plt.subplots(2, 2, figsize=(width, height), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(axes.flat, METHODS):
        data = samples[m]
        pos = np.arange(1, len(data) + 1)
        parts = ax.violinplot(data, positions=pos, widths=0.8, showextrema=False, bw_method="silverman")
        for body in parts["bodies"]:
            body.set_alpha(None)  # violinplot sets alpha 0.3 on face and edge alike; keep the edge opaque
            body.set_facecolor(to_rgba(COLORS[m], 0.22))
            body.set_edgecolor(COLORS[m])
            body.set_linewidth(0.8)
        if truth is not None:
            ax.hlines(truth, pos - 0.32, pos + 0.32, color=INK, lw=1.1, zorder=3)
        ax.set_title(label(m))
        ax.set_xticks(pos, [str(i) for i in pos])
        ax.grid(axis="x", visible=False)
    for ax in axes[1]:
        ax.set_xlabel("ID")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    if truth is not None:
        fig.legend([Line2D([], [], color=INK, lw=1.1)], ["true value"], loc="outside lower center")
    return fig


def prediction_grid(panels, preds, nrows, ylabel, xlabel="time (sec)", vline=None, true_style="-",
                    test_label="test", width=FULL, height=None, sharey=True):
    """Posterior predictive mean and 95% band of every model, one panel per individual.

    ``panels`` is a list of dicts with ``title``, ``obs`` (x, y) and optionally ``true`` (x, y), ``test`` (x, y) or
    ``vline`` (a dotted line at that x, in place of ``vline``); ``preds[method][p]`` is a dict with ``x``, ``mean``,
    ``lower`` and ``upper`` for panel ``p``.
    """

    ncols = int(np.ceil(len(panels) / nrows))
    height = height or 1.45 * nrows + 0.55
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), sharex=True, sharey=sharey,
                             layout="constrained", squeeze=False)
    for p, (ax, panel) in enumerate(zip(axes.flat, panels)):
        for m in METHODS:
            pr = preds[m][p]
            ax.fill_between(pr["x"], pr["lower"], pr["upper"], color=COLORS[m], alpha=0.16, lw=0)
        for m in METHODS:
            pr = preds[m][p]
            ax.plot(pr["x"], pr["mean"], color=COLORS[m], ls=LINESTYLES[m], lw=1.0)
        if "true" in panel:
            ax.plot(*panel["true"], color=INK, ls=true_style, lw=0.9)
        if "test" in panel:
            ax.scatter(*panel["test"], marker="^", facecolor="white", edgecolor=INK, s=10, lw=0.6, zorder=4)
        ax.scatter(*panel["obs"], color=INK, s=4, lw=0, zorder=4)
        if panel.get("vline", vline) is not None:
            ax.axvline(panel.get("vline", vline), color=INK2, ls=":", lw=0.9)
        ax.set_title(panel["title"], fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    extra = [(Line2D([], [], color=INK, ls="", marker="o", ms=2.5), "observed")]
    if any("true" in p for p in panels):
        extra.append((Line2D([], [], color=INK, ls=true_style, lw=0.9), "true"))
    if any("test" in p for p in panels):
        extra.append((Line2D([], [], color=INK, ls="", marker="^", mfc="white", ms=4), test_label))
    legend(fig, kind="band", extra=extra, ncol=4 + len(extra))
    return fig


def boxplots(ax, values, methods, ylabel):
    """One box per model, outlined in the model's colour and lightly filled."""

    parts = ax.boxplot([values[m] for m in methods], widths=0.55, patch_artist=True,
                       flierprops=dict(marker="o", ms=2.5, lw=0))
    for k, m in enumerate(methods):
        parts["boxes"][k].set(facecolor=COLORS[m] + "40", edgecolor=COLORS[m], lw=1.0)
        parts["medians"][k].set(color=COLORS[m], lw=1.6)
        for key in ("whiskers", "caps"):
            for artist in parts[key][2 * k:2 * k + 2]:
                artist.set(color=COLORS[m], lw=1.0)
        parts["fliers"][k].set(markerfacecolor=COLORS[m], markeredgecolor=COLORS[m])
    ax.set_xticks(range(1, len(methods) + 1), [label(m).replace(", ", ",\n") for m in methods])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(ylabel)


def large_scale(ci_length, reduction, width=FULL, height=2.6):
    """The 100-individual experiment: 95% interval lengths, and the reduction against the individual model."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width, height), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.6, 1]))
    boxplots(ax1, ci_length, METHODS, "95% interval length")
    boxplots(ax2, reduction, ["yes/common", "yes/shared"], "reduction against the individual model")
    ax2.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    return fig


def toy_data(panels, width=FULL, height=1.9):
    """Simulated data of a few individuals with the curve they follow.

    ``panels`` is a list of dicts with ``title``, ``curve`` (x, y) and ``obs`` (x, y).
    """

    fig, axes = plt.subplots(1, len(panels), figsize=(width, height), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, panel in zip(axes[0], panels):
        ax.plot(*panel["curve"], color=INK, lw=1.0)
        ax.scatter(*panel["obs"], color=INK2, s=6, lw=0, zorder=3)
        ax.set_title(panel["title"], fontsize=8)
        ax.set_xlabel("$x$")
    axes[0, 0].set_ylabel("$y$")
    fig.legend([Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=INK2, ls="", marker="o", ms=2.5)],
               ["the curve the data follow", "observed"], loc="outside lower center", ncol=2)
    return fig


def wk_models(time, wk2, wk3, r1, width=NARROW, height=2.2):
    """Pressure of the WK2 model and of the WK3 model for several values of R1, with the same flow and C."""

    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    greys = plt.get_cmap("Greys")(np.linspace(0.35, 0.8, len(r1)))
    for p, c in zip(wk3, greys):
        ax.plot(time, p, color=c, lw=0.8)
    ax.plot(time, wk2, color=PHYSICS, lw=1.6)
    peak = int(np.argmax(wk3[-1][: len(time) // 3]))
    top = wk3[-1][peak]
    ax.annotate("", xy=(time[peak], top), xytext=(time[peak], wk2[peak] + 2),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=1))
    ax.text(time[peak], top + 2.5, "$R_1$ increases", color=INK, fontsize=8, ha="center", va="bottom")
    ax.set_ylim(top=top + 14)
    handles = [Line2D([], [], color=PHYSICS, lw=1.6), Line2D([], [], color=greys[len(greys) // 2], lw=0.8)]
    labels = ["WK2", f"WK3, $R_1$ = {r1[0]:g}–{r1[-1]:g}"]
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    ax.set_xlabel("time (sec)")
    ax.set_ylabel("pressure (mmHg)")
    return fig
