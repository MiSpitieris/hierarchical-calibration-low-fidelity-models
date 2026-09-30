# Physics-Informed Multi-Task Gaussian Process Priors for Low-Fidelity Models

Bayesian calibration and correction of **low-fidelity computer models** with
**physics-informed Gaussian process (PI-GP) priors**, extended to the
**multi-task / hierarchical** setting where information is shared across many
units, and to **amortized inference** for fast per-unit posteriors.

This repository builds on the framework introduced in
[*Bayesian Calibration of Imperfect Computer Models using Physics-Informed
Priors*](https://www.jmlr.org/papers/volume24/22-0676/22-0676.pdf) (JMLR, 2023),
extending it from a single unit to populations of units and adding a
simulation-based amortized-inference path.

## Idea

A cheap, misspecified **low-fidelity model** (2-element Windkessel, WK2) is
calibrated against **high-fidelity "reality"** (3-element Windkessel, WK3). A
physics-informed GP prior encodes the low-fidelity physics directly in the
covariance, while a discrepancy term `δ(t)` absorbs the fidelity gap. Sharing
physical parameters and discrepancy structure across units (multi-task /
hierarchical modeling) narrows their posterior intervals several-fold. Whether
the narrowed intervals still contain the physical values depends on the
population prior: the discrepancy makes each unit's interval wide, a population
model that learns the between-unit spread from such intervals collapses it, so
the prior needs a floor on that spread, and the pooled centre is the
low-fidelity model's best fit rather than the physical value (see
`python/experiments/` and `python/wk2_pymc_claude/AMORTIZATION_SCALING.md`, §9).

Physics-informed kernel blocks (Windkessel):

```
K_PP(t,t') = α² exp(-(t-t')²/ρ²)                                  # pressure–pressure
K_PQ(t,t') = α²[1/R + 2C(t-t')/ρ²] exp(-(t-t')²/ρ²)              # pressure–flow
K_QQ(t,t') = α²[1/R² + C²(2/ρ² - 4(t-t')²/ρ⁴)] exp(-(t-t')²/ρ²)  # flow–flow
```

All Stan and Python kernels (and the discrepancy kernel `α_d² exp(-(t-t')²/ρ_d²)`)
use this `exp(-(t-t')²/ρ²)` form. The notebooks' text writes the squared
exponential as `exp(-(t-t')²/2ρ²)`, so a `ρ` in the code equals √2 times the `ρ`
of that notation.

## Repository layout

```
STAN/                     Stan models (toy, WK2, WK2_periodic)
  WK2/                     no-δ, individual-δ, common-δ, shared-δ (+ prediction variants)
STAN_optimized/           faster versions of STAN/ with the same log densities (1.7–4.6× per gradient; its README lists the one behavioural fix)
*.Rmd                      R Markdown notebooks reproducing the study + appendices
WK_numerical_simulators/  WK3 numerical simulator used to generate data
Data/                     inflow data, posterior samples, RMSE/reduction results (.rds)
Figs/                     exported figures
python/                   Python / PyMC port and amortized-inference extension
  paper_notebooks/        the *.Rmd notebooks in Python (same Stan models, run with CmdStanPy)
  paper_notebooks_optimized/  the same notebooks running STAN_optimized/
  experiments/            beyond the paper: HMC scaling test, amortized two-stage inference (GPU)
  wk2_pymc/               faithful PyMC port of the independent WK2 Stan models
  wk2_pymc_claude/        efficiency-tuned twin (batched-Cholesky hierarchical likelihood)
    amortized/            simulation-based amortized inference (NPE / FMPE via sbi)
  notebooks/              interactive PyMC notebooks (nodelta / delta / hierarchical)
  validate_*.py           numerical-equivalence and correctness checks
```

## Model variants

| Variant           | Discrepancy `δ(t)` | Sharing across units |
|-------------------|--------------------|----------------------|
| no-δ              | none               | none (individual)    |
| individual-δ      | per-unit GP        | none (individual)    |
| common-δ          | shared parameters  | hierarchical         |
| shared-δ          | per-unit GP        | hierarchical         |

## Inference paths

1. **MCMC (NUTS)** — Stan (R) and PyMC (Python), for all variants including the
   hierarchical/multi-task models. This is the reference posterior.
2. **Amortized two-stage (GPU)** — a conditional normalizing flow trained on
   simulations proposes each unit's parameters; importance sampling with the
   exact PI-GP likelihood corrects them (stage 1, exact up to Monte Carlo error,
   with Pareto k̂ as the check); the population parameters are then sampled from
   a marginal likelihood estimated from those draws (stage 2, consistent as the
   number of stage-1 draws grows). See `python/experiments/` and
   `python/wk2_pymc_claude/AMORTIZATION_SCALING.md`.

### Status of the amortized extension

- **Current:** `python/experiments/wk_amortized.py` and its notebooks: the
  two-stage method above for the hierarchical WK2 model with discrepancy,
  checked against NUTS, with the coverage study and the anchor-based remedies.
  Its open problem is the stage-2 sampler when the population spread is small.
  A flow-matching estimator (`wk_flow_matching.py`) was tried and is not better
  for this model.
- **Earlier, kept for reference:** the single-unit NPE/FMPE path in
  `python/wk2_pymc_claude/amortized/` (needs `torch` and `sbi`, which the
  repository's `.venv` does not install) and the design notes `AMORTIZATION.md`,
  `AMORTIZATION_POPULATION.md` and `CONJUGACY.md`.

## Setup

### R / Stan

```r
install.packages(c("rstan", "ggplot2", "latex2exp", "ggpubr"))
rstan::rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores() - 1)
```

Reproduce the study:

```r
rmarkdown::render("WK_simulation_study.Rmd")          # main simulation study
rmarkdown::render("WK_simulation_study_appendix.Rmd") # appendix
rmarkdown::render("WK_real_data_predictions.Rmd")     # real-data predictions
```

### Python / CmdStan (no R needed)

[`python/paper_notebooks/`](python/paper_notebooks/README.md) reproduces every
R Markdown notebook in Python, running the same Stan models through CmdStanPy:

```bash
python3 -m venv .venv
.venv/bin/pip install -r python/requirements-paper.txt
.venv/bin/python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.32.2')"
.venv/bin/jupyter lab python/paper_notebooks
```

### Python / PyMC

```bash
python3 -m pip install -r python/requirements.txt            # PyMC models
python3 -m pip install -r python/requirements-notebooks.txt  # + Jupyter notebooks
python3 -m pip install torch sbi                             # amortized inference
```

Validate the Python port and run notebooks:

```bash
python3 python/validate_wk2_independent.py
python3 python/validate_wk2_claude.py
jupyter lab python/notebooks
```

## MCMC diagnostics

Convergence targets: **R-hat < 1.1**, **ESS > 400**, and zero divergent
transitions. The posteriors saved in `Data/` were produced with 3 chains of
1,000 iterations (2,000 in the two toy notebooks) and Stan's default sampler
settings. `WK_simulation_study.Rmd` now carries the longer settings below and
has not been re-run with them (`CHANGES.md`); its Python version has. It runs
3 chains (`seed = 123`) with:

- Individual models (no-δ, individual-δ): `iter = 2000`, `warmup = 1000`,
  `adapt_delta = 0.90`, `max_treedepth = 12`
- Hierarchical models (common-δ, shared-δ): `iter = 1000`, `warmup = 500`,
  `adapt_delta = 0.95`, `max_treedepth = 12`

The model fits in the other notebooks use Stan's default sampler settings with
3 chains (`iter = 1000`, or `iter = 2000` in the two toy-example notebooks).

## Citation

If you use this code, please cite the JMLR paper it builds on:

```bibtex
@article{spitieris2023bayesian,
  title   = {Bayesian Calibration of Imperfect Computer Models using Physics-Informed Priors},
  author  = {Spitieris, Michail and Steinsland, Ingelin},
  journal = {Journal of Machine Learning Research},
  volume  = {24},
  number  = {108},
  pages   = {1--39},
  year    = {2023},
  url     = {https://www.jmlr.org/papers/volume24/22-0676/22-0676.pdf}
}
```

## License

MIT — see [LICENSE](LICENSE).
