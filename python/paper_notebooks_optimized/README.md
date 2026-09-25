# The paper's notebooks with the optimized Stan models

The same seven notebooks as [`../paper_notebooks/`](../paper_notebooks/README.md),
running the models in [`STAN_optimized/`](../../STAN_optimized/README.md)
instead of `STAN/`. The data, seeds, sampler settings, figures and comparisons
with the paper's saved results are the same. The notebooks use the helper
modules in `../paper_notebooks/`, so the setup described there applies
unchanged.

| Notebook | Paper section |
|---|---|
| [`toy_paper_code.ipynb`](toy_paper_code.ipynb) | Toy example, Section 4 |
| [`toy_appendix.ipynb`](toy_appendix.ipynb) | Toy example, Appendix |
| [`large_scale_exp.ipynb`](large_scale_exp.ipynb) | Large-scale experiment (100 individuals) |
| [`WK_simulation_study.ipynb`](WK_simulation_study.ipynb) | Windkessel simulation study, Section 5.2 |
| [`WK_simulation_study_appendix.ipynb`](WK_simulation_study_appendix.ipynb) | Simulation-study predictions, Appendix |
| [`WK_real_data.ipynb`](WK_real_data.ipynb) | Real data, Section 5 |
| [`WK_real_data_predictions.ipynb`](WK_real_data_predictions.ipynb) | Real-data predictions, Appendix |

## Compared with `../paper_notebooks/`

- **Same results up to Monte Carlo error.** The optimized models have the same
  log densities as the originals, but rounding in the last digits changes the
  sampler's path, so the draws are not identical.
- **Faster.** All seven took 29 minutes instead of 86 (table below).
- **Flow predictions at the right times.** `WK_real_data_predictions` predicts
  flow at the flow test times. The periodic prediction programs in `STAN/` use
  the pressure test times, so the flow figure in
  `../paper_notebooks/WK_real_data_predictions.ipynb` is off in time.

## Evaluating predictions and parameters

These notebooks add two evaluations ([`scoring.py`](../paper_notebooks/scoring.py)).

**Predictions** are scored with the continuous ranked probability score,
CRPS(F, y) = E|X − y| − ½ E|X − X′|. It is a proper score in the units of y
(lower is better) that is low only when a predictive distribution is both sharp
and centred on what is observed. Each table gives the skill score relative to
fitting every individual separately with δ (no-with δ). In the simulations the
true curves are noise-free while the predictive draws include observation
noise, so the predictions are scored against a new noisy observation, with the
expectation over the known noise computed exactly (`scoring.crps_noisy`).

**Parameters** of the misspecified low-fidelity model are not expected to be
centred on the physical values, only to contain them. They are therefore judged
by the coverage of their central 50%, 80% and 95% posterior intervals (per
parameter, pooled over parameters, and for all parameters at once), by the
width of their 95% intervals, and by the rank correlation between posterior
medians and true values, which shows whether the posteriors still tell the
individuals apart. In the simulation study the coverage is also given against
θ\*, the WK2 parameters that best fit the noise-free WK3 pressure. The gap
between θ\* and the physical values is the structural bias of the low-fidelity
model.

| Notebook | Predictions (CRPS) | Parameters (coverage and width) |
|---|---|---|
| `toy_paper_code` | | u |
| `toy_appendix` | against new observations of reality, also split into interpolation and extrapolation | |
| `large_scale_exp` | | u for 100 individuals, plus PIT histograms |
| `WK_simulation_study` | | R and C, against the physical values and θ\* |
| `WK_simulation_study_appendix` | pressure and flow, against new observations | the paper's posteriors of R and C |
| `WK_real_data_predictions` | pressure and flow, against the held-out test observations | |

## Runtime

Both sets were run on the same machine under the same conditions, 3 chains per
model:

| Notebook | `../paper_notebooks/` | here |
|---|---:|---:|
| `WK_real_data` | 30 min | 6.5 min |
| `large_scale_exp` | 20 min | 8.7 min |
| `WK_simulation_study` | 19 min | 6.8 min |
| `toy_appendix` | 12.6 min | 5.0 min |
| `WK_simulation_study_appendix` | 2.2 min | 0.8 min |
| `toy_paper_code` | 1.7 min | 1.1 min |
| `WK_real_data_predictions` | 1.2 min | 0.4 min |
