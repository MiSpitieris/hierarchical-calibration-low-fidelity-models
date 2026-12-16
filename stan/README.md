# Stan models

The Stan models of the paper, run with CmdStan 2.32 through `src/hiercal/stan_runner.py`
(the case studies) and `src/hiercal/amortized.py` (the NUTS references of Section 7).

| Folder | Models | Used in |
|---|---|---|
| `toy/` | the toy example | Section 5.1, Appendices SM3 and SM5 |
| `wk2/` | WK2 with physics-informed priors, squared exponential kernels | Section 5.2, Appendices SM4.3 and SM7.6 |
| `wk2_periodic/` | the same with periodic kernels | Section 6, Appendix SM4.4 |
| `amortized/` | the adapted hierarchical model of Section 7 and its individual model, with the shared WK2 functions | Section 7, Appendix SM7 |

The models in `toy/`, `wk2/` and `wk2_periodic/` are faster versions of the
models of the paper's original R code (folder `STAN/`, with the folders
`WK2/` and `WK2_periodic/`, in the history of this repository), with the same
file names. Each file keeps its original's data, parameters, priors and
outputs. The one exception is the prediction programs, which also need the
posterior draws of `mu_wk2` (see Bugs fixed).

The four fitting programs of each folder are the four models of Table 1:
`*nodelta*` (individual, no δ), `*_delta*` (individual), `*common_delta*`
(hierarchical, common δ) and `*shared_delta*` (hierarchical δ). The `*_pred`
programs make the predictions from posterior draws.

## What changed

1. **Data-only terms are computed once.** The time differences, and in the
   periodic models every `sin`/`cos` term (they depend only on the times and
   the period `p`), are computed in `transformed data` instead of at every
   gradient evaluation.
2. **No repeated work inside a covariance entry.** Each exponential is computed
   once and reused, the flow–pressure block is the transpose of the
   pressure–flow block, and the kernels are whole-matrix expressions.
3. **Repeated time points are evaluated once.** The kernels are computed on the
   distinct times and then expanded to the observations. The two cardiac cycles
   share a time grid, so the simulation study needs about a quarter of the
   exponentials, and the toy data (3 replicates) about a ninth.
4. **Hierarchical models.** In common-δ models the discrepancy block is computed
   once when all individuals share their pressure times (and period). The
   likelihood is evaluated per individual as each covariance is built, instead
   of first storing every Cholesky factor.
5. **Prediction programs.** The training covariance of each posterior draw is
   factorized once and reused for the flow predictions (the originals
   factorized it twice), and the prediction-time differences are data. The
   random draws are made in the original order.
6. **Toy models** use Stan's `gp_exp_quad_cov`, which has analytic gradients,
   and `add_diag` instead of adding a full diagonal matrix.

The files also use the current array syntax (`array[N] real x`), so they run on
Stan 2.33 and later as well as on 2.32. The originals need 2.32 or earlier.

## Bugs fixed

**The prior mean in the predictions (2026-10-02).** The four WK prediction
programs (`WK2_delta_pred`, `WK2_nodelta_pred` and the periodic versions)
computed V*ᵀ(K + S)⁻¹y: they never subtracted the fitted models' prior mean
μ = [μ_wk2; μ_wk2 / R] from the data nor added it back at the test points,
which is a prediction under a zero prior mean. They now implement the prediction
equations of Appendix SM1.2, conditioning on y − μ and adding μ_wk2
(pressure) or μ_wk2 / R (flow) at the test points, and they take the posterior
draws of `mu_wk2` as an extra data vector (stored for every model in `data/`).
On the paper's posteriors the fixed programs match the exact Gaussian
conditional; the pressure RMSE of the model without δ falls from 9.49 to 7.41
(simulation) and from 9.15 to 8.75 (real data), the δ models change by
0.01–0.2, and the flow predictions change for every model. Table 2 of the paper
uses the fixed programs.

**Flow test times.** Both periodic prediction programs (`WK2_per_nodelta_pred.stan`,
`WK2_per_delta_pred.stan`) passed the pressure test times `tP_pred` where the
flow test times `tI_pred` belong, so flow was predicted at the wrong times. The
optimized versions use `tI_pred`. This changes only the flow predictions of the
real-data appendix; the real test data have different pressure and flow times.

## Verification

Every model was run next to its original in `STAN/` with CmdStan 2.32.2:

- **Fitting models (17):** at posterior draws from a short run of the original,
  the log density agrees to 4e-14 and its gradient to 3e-12 (relative), and the
  parameters and outputs have the same names in the same order.
- **Prediction programs (4):** before the prior-mean fix, with the same seed
  and the paper's posteriors the prediction draws agreed to 2e-6 (relative),
  and the predictive means and 95% intervals over 1,500 draws to 1e-7 mmHg and
  2e-4 ml/min (the periodic programs compared with `tI_pred = tP_pred`, the
  times the originals use). After the fix they differ by design; see Bugs fixed.

## Speed

CmdStan time per gradient evaluation (per leapfrog step), 1 chain, same data,
seed and settings for both versions:

| Model | original `STAN/` (ms) | `stan/` (ms) | Speed-up |
|---|---:|---:|---:|
| `toy/toy_delta` | 0.091 | 0.053 | 1.7× |
| `toy/toy_common_delta` | 0.79 | 0.44 | 1.8× |
| `toy/toy_shared_delta` | 0.78 | 0.44 | 1.8× |
| `toy/toy_shared_delta_pred` | 2.53 | 1.28 | 2.0× |
| `wk2/WK2_nodelta` | 0.62 | 0.18 | 3.4× |
| `wk2/WK2_delta` | 0.55 | 0.18 | 3.1× |
| `wk2/WK2_common_delta` | 3.37 | 1.44 | 2.3× |
| `wk2/WK2_shared_delta` | 2.55 | 1.51 | 1.7× |
| `wk2_periodic/WK2_per_nodelta` | 1.22 | 0.27 | 4.6× |
| `wk2_periodic/WK2_delta_per` | 1.27 | 0.29 | 4.4× |
| `wk2_periodic/WK2_common_delta_per` | 10.1 | 2.30 | 4.4× |
| `wk2_periodic/WK2_shared_delta_per` | 10.3 | 2.30 | 4.5× |

A full run of the prediction programs with 1,500 posterior draws took 3.1 s →
0.9 s (`WK2_delta_pred`) and 1.8 s → 0.5 s (`WK2_per_delta_pred`).

