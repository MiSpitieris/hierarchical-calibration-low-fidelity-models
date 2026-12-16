"""The convergence diagnostics of the paper's fits, collected into the appendix table.

Every fit that the notebooks of ``paper_notebooks_optimized`` run is recorded by
``stan_runner.collect_diagnostics`` as one row of
``results/diagnostics_<notebook>.csv``. This module aggregates those rows to one row per
study and model and writes the body of the appendix table to
``results/diagnostics_table.tex``, in the same way as the prediction tables.

Run it after the notebooks:

    python python/paper_notebooks/diagnostics_table.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import paper_figures as pf
import plots

RESULTS = Path(__file__).resolve().parents[1] / "paper_notebooks_optimized" / "results"

# The notebooks behind the studies of the paper. The two prediction notebooks are left out:
# they run generated quantities on the saved draws and fit no model.
STUDIES = [
    ("toy_paper_code", r"Toy example (Section~\ref{sec:toy})"),
    ("toy_appendix", r"Toy example, predictions (Appendix~\ref{app:toy})"),
    ("WK_simulation_study", r"WK simulation (Section~\ref{sec:WK_sim})"),
    ("WK_real_data", r"WK real data (Section~\ref{sec:WK_real})"),
    ("large_scale_exp", r"100 individuals (Appendix~\ref{app:large})"),
]

# The Stan files of the four models, once the toy/WK2, periodic and prediction parts of the
# name are removed, in the order the paper uses them.
KEYS = {"nodelta": "no-without", "delta": "no-with",
        "common_delta": "yes/common", "shared_delta": "yes/shared"}


def _key(model: str) -> str:
    """The method key of a Stan file: ``WK2_common_delta_per`` is ``yes/common``."""

    name = model.replace("_pred", "").replace("_per", "").replace("WK2_per_", "")
    name = name.replace("WK2_", "").replace("toy_", "")
    return KEYS[name]


def collect(results: Path = RESULTS) -> pd.DataFrame:
    """One row per study and model: fits, divergent transitions, the largest R-hat and the
    smallest bulk and tail effective sample sizes over every fit and every parameter."""

    rows = []
    for notebook, study in STUDIES:
        recorded = pd.read_csv(results / f"diagnostics_{notebook}.csv")
        recorded["key"] = recorded["model"].map(_key)
        for method in plots.METHODS:
            fits = recorded[recorded["key"] == method]
            if fits.empty:
                continue
            rows.append({
                "study": study, "model": pf.NAMES[method], "fits": len(fits),
                "divergent": int(fits["divergent"].sum()),
                "treedepth": int(fits["max_treedepth_hit"].sum()),
                "max_rhat": fits["max_rhat"].max(),
                "min_ess_bulk": fits["min_ess_bulk"].min(),
                "min_ess_tail": fits["min_ess_tail"].min(),
                "draws": int((fits["iter"] - fits["warmup"]).iloc[0] * fits["chains"].iloc[0]),
            })
    return pd.DataFrame(rows)


def latex(table: pd.DataFrame) -> str:
    """The body of the appendix table, to be pasted into ``appendix.tex``."""

    lines, previous = [], None
    for _, row in table.iterrows():
        if previous is not None and row["study"] != previous:
            lines.append(r"    \midrule")
        study = row["study"] if row["study"] != previous else ""
        lines.append(f"    {study} & {row['model']} & {row['fits']} & {row['divergent']} & "
                     f"{row['max_rhat']:.3f} & {row['min_ess_bulk']:.0f} & {row['min_ess_tail']:.0f}\\\\")
        previous = row["study"]
    return "\n".join(lines) + "\n"


def main() -> None:
    table = collect()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    out = RESULTS / "diagnostics_table.tex"
    out.write_text(latex(table))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
