# The paper's notebooks in Python

Python versions of the seven R Markdown notebooks at the repository root. They
fit the same Stan models (`STAN/`) to the same data, with the same seeds and
sampler settings, but through [CmdStanPy](https://mc-stan.org/cmdstanpy/)
instead of rstan, so they need neither R nor root access.

| R notebook | Python notebook | Paper section |
|---|---|---|
| `toy_paper_code.Rmd` | [`toy_paper_code.ipynb`](toy_paper_code.ipynb) | Toy example, Section 4 |
| `toy_appendix.Rmd` | [`toy_appendix.ipynb`](toy_appendix.ipynb) | Toy example, Appendix |
| `large_scale_exp.Rmd` | [`large_scale_exp.ipynb`](large_scale_exp.ipynb) | Large-scale experiment (100 individuals) |
| `WK_simulation_study.Rmd` | [`WK_simulation_study.ipynb`](WK_simulation_study.ipynb) | Windkessel simulation study, Section 5.2 |
| `WK_simulation_study_appendix.Rmd` | [`WK_simulation_study_appendix.ipynb`](WK_simulation_study_appendix.ipynb) | Simulation-study predictions, Appendix |
| `WK_real_data.Rmd` | [`WK_real_data.ipynb`](WK_real_data.ipynb) | Real data, Section 5 |
| `WK_real_data_predictions.Rmd` | [`WK_real_data_predictions.ipynb`](WK_real_data_predictions.ipynb) | Real-data predictions, Appendix |

The notebooks are saved with their outputs, so the results can be read without
running them. [`../paper_notebooks_optimized/`](../paper_notebooks_optimized/README.md)
has the same notebooks running the faster, equivalent models in `STAN_optimized/`.

## Setup

From the repository root (no sudo needed):

```bash
python3 -m venv .venv
.venv/bin/pip install -r python/requirements-paper.txt
.venv/bin/python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.32.2')"
.venv/bin/jupyter lab python/paper_notebooks
```

CmdStan must be 2.32.x, because the hierarchical models declare arrays with the
syntax Stan 2.33 removed. `install_cmdstan` builds it in `~/.cmdstan`, which
takes a few minutes. To use a copy elsewhere, set `CMDSTAN` to its directory.
In VS Code, open a notebook and select the `.venv` interpreter
(`.vscode/settings.json` already points to it).

Each notebook runs 3 chains in parallel. On the machine they were run on,
`WK_real_data_predictions`, `toy_paper_code` and `WK_simulation_study_appendix`
took 1–2 minutes, `toy_appendix` 13, `large_scale_exp` and
`WK_simulation_study` about 20, and `WK_real_data` about 30.

## How they match the R notebooks

- **Same data.** `rcompat.RRandom` reimplements R's random number generator
  (Mersenne-Twister with R's seeding, inversion for normals, rejection sampling
  for `sample`), so `set_seed`, `runif`, `rnorm` and `sample` return what R's
  functions return. `WK_simulation_study.ipynb` checks its simulated data against
  the data stored with the paper's posteriors in `Data/post_wk2.rds`.
- **Same models and settings.** `stan_runner.stan()` takes rstan's arguments:
  `iter` includes warmup, `control=dict(adapt_delta=..., max_treedepth=...)`, a
  seed, and chains run in parallel. The prediction models run through
  `stan_runner.fixed_param()`, the equivalent of `algorithm = "Fixed_param"`.
- **Same inputs for the appendices.** The two appendix notebooks load the
  paper's saved posteriors from `Data/`, as the R versions do.
- **Checked against the paper.** Where an R notebook saved a result in `Data/`
  (uncertainty reductions, prediction RMSEs), the Python notebook prints it next
  to its own. The appendix RMSEs, which reuse the paper's posteriors, agree to
  two decimals. Refitted results agree up to Monte Carlo error, because the
  posterior draws differ from rstan's. The paper's saved draws also have the
  same log density (`lp__`) under the current models and data, so they come from
  exactly these models.
- **Monte Carlo error.** The real-data C reductions vary most between runs: the
  no-with δ posterior of C has a long right tail, and its 97.5% quantile from
  1,500 draws is noisy (see the note in `WK_real_data.ipynb`). Increase `iter`
  for stable numbers.

## Differences from the R notebooks

- Figures use matplotlib instead of ggplot2, with panels in numeric ID order.
- In the appendix C-posterior figures each panel shows its own model. The R code
  fills `C_ycd` from the shared-δ posterior and `C_ysd` from the common-δ
  posterior, which swaps those two panels.
- `WK_simulation_study_appendix`: the R-posterior figure marks R1 + R2 (the WK3
  resistance that the WK2 R estimates, as in the main CI figure) instead of R2,
  and the true curve in the flow figure is the 0.95-scaled inflow the data were
  simulated from.
- `WK_real_data_predictions` also plots the flow predictions and the R
  posteriors, which the R version skips. The periodic prediction programs in
  `STAN/` make the flow predictions at the pressure test times, so that figure
  is off in time; the version in `../paper_notebooks_optimized/` is correct.
- `WK_simulation_study` computes the uncertainty-reduction table, which is
  `eval=FALSE` in the R version.

## Files

- `rcompat.py`: R's random number generator, `seq(by = )`, index rounding and `.rds` reading
- `windkessel.py`: port of `WK_numerical_simulators/WK2and3_sim_fn.R`, plus the
  WK2 parameters that best fit a given pressure curve
- `stan_runner.py`: CmdStan setup, compilation into `.stan_build/` (git-ignored) and rstan-style sampling
- `plots.py`: the notebooks' figures
- `scoring.py`: CRPS of predictive draws, and coverage, width and PIT values of
  parameter posteriors, used by `../paper_notebooks_optimized/`
