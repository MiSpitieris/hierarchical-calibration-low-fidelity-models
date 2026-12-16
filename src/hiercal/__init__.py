"""Hierarchical Bayesian calibration of low-fidelity models with physics-informed Gaussian process priors.

The modules behind the paper's notebooks and scripts:

- ``paths``: the folders of the repository;
- ``stan_runner``: running the Stan models with CmdStan 2.32 and recording their diagnostics;
- ``rcompat``: R's random number generator and reading of the ``.rds`` data;
- ``windkessel``: the WK2 and WK3 simulators;
- ``scoring``: CRPS, log scores and interval coverage;
- ``plots``, ``paper_figures``: the figures;
- ``diagnostics_table``: Table SM5 (``python -m hiercal.diagnostics_table``);
- ``amortized``: the amortized two-stage scheme of Section 4 (needs ``torch`` and ``zuko``).
"""

__version__ = "1.0.0"
