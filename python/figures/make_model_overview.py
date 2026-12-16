"""Model overview figure (Figure 1 of the paper) in TikZ: the population level, two individuals (1 and M), each with its
physical parameters, the low-fidelity physics (WK2), the discrepancy (WK3 minus WK2) and the data (WK3 plus noise).
The curves are computed with the repository's simulator. Writes model_overview.tex next to this script; compile it with pdflatex to get model_overview.pdf."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # the repository
sys.path.insert(0, str(ROOT / "python" / "paper_notebooks"))
from rcompat import read_rds, round_index  # noqa: E402
from windkessel import fit_wk2_pressure, wk2_simulate, wk3_simulate  # noqa: E402

HERE = Path(__file__).resolve().parent
d = read_rds(ROOT / "Data/Inflow_time.rds")
flow, time = d["inflow"].to_numpy() * 0.95, d["time"].to_numpy()

# two individuals: little and more discrepancy (R1), as in the WK simulation study
people = [dict(R2=1.0, C=1.1, R1=0.04), dict(R2=1.3, C=0.95, R1=0.10)]
rng = np.random.default_rng(3)
curves = []
for p in people:
    P3 = wk3_simulate(flow, time, R=p["R2"], C=p["C"], Z=p["R1"])
    Rs, Cs = fit_wk2_pressure(flow, time, P3)
    P2 = wk2_simulate(flow, time, R=Rs, C=Cs)
    idx = round_index(len(time), 16)
    curves.append(dict(P3=P3, P2=P2, delta=P3 - P2, t_obs=time[idx], y_obs=P3[idx] + rng.normal(0, 4, idx.size)))

# common scales across the two individuals, so that their differences show
W, H = 2.7, 1.25          # size of the latent-field panels (cm)
WY, HY = 3.3, 1.45         # size of the data panels (cm)
t0, t1 = time.min(), time.max()
p_lo = min(min(c["P2"].min(), c["P3"].min(), c["y_obs"].min()) for c in curves) - 2
p_hi = max(max(c["P2"].max(), c["P3"].max(), c["y_obs"].max()) for c in curves) + 2
d_abs = max(np.abs(c["delta"]).max() for c in curves) * 1.1


def coords(t, v, w, h, lo, hi, n=70):
    """TikZ coordinates of (t, v) scaled into a w x h box, thinned to about n points."""
    keep = np.unique(np.linspace(0, len(t) - 1, min(n, len(t))).round().astype(int))
    x = (t[keep] - t0) / (t1 - t0) * w
    y = (v[keep] - lo) / (hi - lo) * h
    return " ".join(f"({a:.3f},{b:.3f})" for a, b in zip(x, y))


def dots(t, v, w, h, lo, hi):
    x = (t - t0) / (t1 - t0) * w
    y = (v - lo) / (hi - lo) * h
    return "\n".join(f"      \\fill[ink] ({a:.3f},{b:.3f}) circle (0.028);" for a, b in zip(x, y))


def individual(c, xc, label, key):
    """The card of one individual, centred at x = xc; key makes its node names unique."""
    eta = coords(time, c["P2"], W, H, p_lo, p_hi)
    delta = coords(time, c["delta"], W, H, -d_abs, d_abs)
    zero = (0 - (-d_abs)) / (2 * d_abs) * H
    truth = coords(time, c["P3"], WY, HY, p_lo, p_hi)
    eta_y = coords(time, c["P2"], WY, HY, p_lo, p_hi)
    obs = dots(c["t_obs"], c["y_obs"], WY, HY, p_lo, p_hi)
    gap = 1.72  # centres of the two latent-field panels at -gap and +gap
    return rf"""
  % ---------------------------------------------------------------- individual {label}
  \begin{{scope}}[shift={{({xc},0)}}]
    \fill[card, rounded corners=6pt] (-3.6,-1.6) rectangle (3.6,-8.75);
    \node[param] (phi{key}) at (-{gap},-2.4) {{$\bm{{\phi}}_{label}$}};
    \node[param] (om{key})  at ( {gap},-2.4) {{$\bm{{\omega}}_{label}$}};
    % latent field: the low-fidelity physics and the discrepancy
    \begin{{scope}}[shift={{(-{gap}-{W / 2:.3f},-5.0)}}]
      \fill[white, rounded corners=2pt] (-0.08,-0.1) rectangle ({W + 0.08:.3f},{H + 0.1:.3f});
      \draw[phys, line width=1.3pt, line join=round] plot coordinates {{{eta}}};
      \coordinate (etaBot{key}) at ({W / 2:.3f},-0.12);
    \end{{scope}}
    \node[font=\footnotesize, text=phys, anchor=south] at (-{gap},-3.66) {{$\bm{{\eta}}_{label}$: low-fidelity physics}};
    \begin{{scope}}[shift={{({gap}-{W / 2:.3f},-5.0)}}]
      \fill[white, rounded corners=2pt] (-0.08,-0.1) rectangle ({W + 0.08:.3f},{H + 0.1:.3f});
      \draw[ink2, line width=0.4pt, dash pattern=on 1.5pt off 1.5pt] (0,{zero:.3f}) -- ({W:.3f},{zero:.3f});
      \draw[disc, line width=1.3pt, line join=round] plot coordinates {{{delta}}};
      \coordinate (dBot{key}) at ({W / 2:.3f},-0.12);
    \end{{scope}}
    \node[font=\footnotesize, text=disc, anchor=south] at ({gap},-3.66) {{$\bm{{\delta}}_{label}$: discrepancy}};
    \node[font=\Large, text=ink2] at (0,-4.37) {{$+$}};
    % data: the physics (thin, blue) and physics plus discrepancy (black) with the noisy observations
    \begin{{scope}}[shift={{(-{WY / 2:.3f},-8.45)}}]
      \fill[obsfill, rounded corners=2pt] (-0.1,-0.1) rectangle ({WY + 0.1:.3f},{HY + 0.1:.3f});
      \draw[phys, line width=0.6pt, line join=round, opacity=0.85] plot coordinates {{{eta_y}}};
      \draw[ink, line width=0.75pt, line join=round] plot coordinates {{{truth}}};
{obs}
      \coordinate (yTop{key}) at ({WY / 2:.3f},{HY + 0.12:.3f});
    \end{{scope}}
    \node[font=\footnotesize, text=ink, anchor=south] at (0,-6.86) {{$\mathbf{{y}}_{label}$: data}};
    % the individual
    \begin{{scope}}[shift={{(-2.85,-7.55)}}, ink]
      \fill (0,0.62) circle (0.13);
      \fill[rounded corners=2.5pt] (-0.17,0.44) -- (0.17,0.44) -- (0.2,0.02) -- (-0.2,0.02) -- cycle;
      \fill (-0.13,0.02) rectangle (-0.03,-0.38);
      \fill (0.03,0.02) rectangle (0.13,-0.38);
    \end{{scope}}
    \node[font=\footnotesize\bfseries, text=ink, anchor=north, align=center, inner sep=1pt] at (-2.85,-8.0)
      {{individual\\[-1pt]${label}$}};
    % arrows within the individual
    \draw[arr] (phi{key}) -- (-{gap},-3.3);
    \draw[arr] (om{key}) -- ({gap},-3.3);
    \draw[arr] ($(etaBot{key})+(0.4,0)$) -- ($(yTop{key})+(-0.4,0.44)$);
    \draw[arr] ($(dBot{key})+(-0.4,0)$) -- ($(yTop{key})+(0.4,0.44)$);
  \end{{scope}}"""


body = individual(curves[0], -3.9, "1", "a") + individual(curves[1], 3.9, "M", "b")
tex = rf"""\documentclass[border=2pt]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{amsmath,bm}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,calc}}
\definecolor{{phys}}{{HTML}}{{2A78D6}}
\definecolor{{disc}}{{HTML}}{{EB6834}}
\definecolor{{ink}}{{HTML}}{{0B0B0B}}
\definecolor{{ink2}}{{HTML}}{{52514E}}
\definecolor{{cardfill}}{{HTML}}{{F4F3EF}}
\definecolor{{obsfill}}{{HTML}}{{E7E5DF}}
\begin{{document}}
\begin{{tikzpicture}}[
    card/.style={{fill=cardfill}},
    param/.style={{circle, draw=ink, line width=0.6pt, fill=white, minimum size=0.82cm, inner sep=0pt}},
    arr/.style={{-{{Stealth[length=2.2mm, width=1.6mm]}}, line width=0.6pt, draw=ink2}},
  ]
  \node[param, minimum size=0.95cm] (psi) at (0,0) {{$\bm{{\psi}}$}};
  \node[anchor=west, font=\small, text=ink, align=left] at (0.65,0)
    {{global parameters, shared by all individuals}};
{body}
  % sharing: the population to each individual's parameters
  \foreach \n in {{phia,oma,phib,omb}} {{
    \draw[arr] (psi) -- (\n);
  }}
  \node[font=\Large, text=ink2] at (0,-5.1) {{$\cdots$}};
\end{{tikzpicture}}
\end{{document}}
"""
(HERE / "model_overview.tex").write_text(tex)
print("wrote", HERE / "model_overview.tex")
print("theta* of the two individuals:", [np.round(fit_wk2_pressure(flow, time, c["P3"]), 3).tolist() for c in curves])
print("max |delta|:", [round(float(np.abs(c["delta"]).max()), 1) for c in curves], "mmHg")
