
# Optimization Changes and Improvements

This document describes the changes this repository makes to the upstream
implementation,
[MiSpitieris/Learning-Physics-between-DTs](https://github.com/MiSpitieris/Learning-Physics-between-DTs),
to speed up the Stan models and adjust the MCMC settings. Of the upstream R and
Stan code, only the six files in `STAN/WK2/` and four R Markdown notebooks were
changed; the toy and `WK2_periodic` models, the WK3 simulator, `Data/` and
`Figs/` are identical to upstream.

## Fixes (2026-09-23)

A comparison against upstream found problems introduced by these changes. They
are fixed, and the rest of this file was corrected to match the code.

- **`WK2_shared_delta.stan` added the discrepancy covariance twice.** The rewrite
  merged `K_delta` into the `KP` loop but kept the separate `K_delta` loop as
  well, so the pressure block got `2·α_d²·k_δ` instead of `α_d²·k_δ`. It is now
  added once, as upstream does: run with CmdStan 2.32.2, the fixed covariance
  matches upstream to within the `1e-9` jitter and the log density to about
  `2e-10`. The PyMC ports' `mirror_stan_double_delta` flag, which reproduced the
  bug, now defaults to `False`. `Data/` and `Figs/` are byte-identical to
  upstream, so the committed results were not produced with the bug.
- **Hard-coded working directory removed** from four notebooks (see section 3).
- **`WK_simulation_study.Rmd` could not knit.** With the new sampler settings the
  individual fits keep 3,000 draws and the common-δ fit 1,500, but the matrices
  holding the individual-fit draws were sized from the common-δ fit, which R
  rejects. They are now built from each fit's own draws.

## 1. Stan Code Optimizations

### Mathematical Operation Improvements

The rewritten blocks replace `pow()` with `square()`/`inv_square()` and
pre-compute repeated terms:

#### Before (Original):
```stan
// Inefficient pow() operations
K[i,j] = pow(alpha, 0.2e1) * exp(-pow(tP[i] - tP[j], 0.2e1) * pow(rho, -0.2e1));
K[nP + i, nP + i] = pow(R, -0.2e1) * exp(-pow(tI[i] - tI[i], 0.2e1) * pow(rho, -0.2e1));
```

#### After (Optimized):
```stan
// Pre-computed values and efficient operations
real alpha2 = square(alpha);
real rho_inv2 = inv_square(rho);
real R_inv2 = square(inv(R));

real dist2 = square(tP[i] - tP[j]);
K[i,j] = alpha2 * exp(-dist2 * rho_inv2);
K[nP + i, nP + i] = alpha2 * (R_inv2 + C2 * 2.0 * rho_inv2) + sigmaI2;
```

### Files Modified:

Each rewritten function was run next to its upstream version with CmdStan
2.32.2. They agree to rounding error (below `4e-12`), apart from the `1e-9`
jitter and the shared-δ bug above.

#### `WK2_common_delta.stan`
- Replaced all `pow(x, 0.2e1)` with `square(x)` and `pow(x, -0.2e1)` with `inv_square(x)`
- Pre-computed frequently used values: `alpha2`, `rho_inv2`, `R_inv2`, `C2`
- Simplified the KI diagonal (zero distance)
- Added the discrepancy terms directly into `K` instead of a separate `KB` matrix
- Added numerical stability jitter: `K[i,i] = K[i,i] + 1e-9`

#### `WK2_delta.stan`
- Rewrote the `KP` + `K_delta` and `KPI` blocks; `KIP` and `KI` still use `pow()`
- Removed the separate `KB` matrix
- No jitter

#### `WK2_nodelta.stan`
- Rewrote the `KP` block and simplified `mu_fn`; `KPI`, `KIP` and `KI` still use `pow()`
- No jitter

#### `WK2_shared_delta.stan`
- Rewrote the `KP`, `K_delta`, `KPI` and `KI` blocks and removed the separate `KB` matrix
- Added numerical stability jitter
- Added `K_delta` twice until the 2026-09-23 fix (see Fixes)

#### `WK2_delta_pred.stan` & `WK2_nodelta_pred.stan`
- Rewrote `mu_fn`, `KP_pred`, and `KP_Bias` (delta) or `KPI_pred` (no-delta)
- The main `K_wk2` function and the other helpers are unchanged from upstream

## 2. MCMC Sampling Settings

Only `WK_simulation_study.Rmd` changed; upstream fitted all four models with
`chains=3, iter=1000, seed=123` and Stan's default sampler settings.

**Model 1 & 2 (Individual models):**
```r
# Before
iter=1000

# After
iter=2000, warmup=1000,
control = list(adapt_delta = 0.90, max_treedepth = 12)
```

**Model 3 (Common delta) and Model 4 (Shared delta):**
```r
# Before
iter=1000

# After (warmup=500 is explicit for Model 3 and Stan's default for Model 4)
iter=1000, warmup=500,
control = list(adapt_delta = 0.95, max_treedepth = 12)
```

The R notebook has not been re-run with these settings. Its Python version,
`python/paper_notebooks/WK_simulation_study.ipynb`, runs the same settings with
CmdStan 2.32: no divergent transitions in any of the four models, and for `R`
and `C` in the hierarchical models R-hat ≤ 1.003 and ESS ≥ 1,100.

## 3. Working Directory

An earlier revision added
`knitr::opts_knit$set(root.dir = "/Users/michailspitieris/...")` to
`WK_simulation_study.Rmd`, `WK_simulation_study_appendix.Rmd`,
`WK_real_data.Rmd` and `WK_real_data_predictions.Rmd` for VS Code. That path
exists only on the original machine, and `root.dir` only affects knitting, where
knitr already evaluates chunks in the notebook's own directory (the repository
root). The line was removed on 2026-09-23. For interactive use, start R in the
repository root.

## 4. Numerical Stability

`WK2_common_delta.stan` and `WK2_shared_delta.stan` add a small jitter to the
diagonal before the Cholesky decomposition; the other Stan models do not:

```stan
for(i in 1:(nP + nI)) {
  K[i,i] = K[i,i] + 1e-9;
}
```

At the test point used for the 2026-09-23 check, the jitter changes the shared-δ
log density by about `2e-10`.

## 5. Code Quality Improvements

1. **Mathematical simplification:** `square(x)` instead of `pow(x, 2)`,
   `inv_square(x)` instead of `pow(x, -2)`, and pre-computed repeated terms.
2. **Memory:** the separate `KB` discrepancy matrix was dropped; its entries are
   added directly into `K`.
3. **Loops:** diagonal entries use the zero-distance simplification, and `KIP` is
   computed directly or as the transpose of `KPI`.

## Performance Benchmarks

These figures come from the original version of this file. The repository has
no benchmark script for the Stan models and they have not been re-measured, so
treat them as unverified. The shared-δ figure refers to the version that added
the discrepancy twice.

- **WK2_common_delta.stan**: ~45% faster execution
- **WK2_shared_delta.stan**: ~60% faster execution
- **WK2_delta.stan**: ~35% faster execution
- **WK2_nodelta.stan**: ~30% faster execution
- **Peak memory usage**: 20-30% lower

## Compatibility Notes

### R Version Compatibility:
- **Tested with R 4.5.1**
- **Compatible with rstan 2.32.x**
- The hierarchical Stan models declare arrays with the syntax Stan 2.33 removed
  (`real x[N]`), so they need rstan/Stan 2.32 or earlier, or conversion with
  stanc's `--print-canonical` flag.

### Environment Support:
- RStudio, VS Code, Jupyter (R kernel) and `Rscript`: run from the repository root.

## Future Recommendations

### For Further Optimization:
1. **GPU Acceleration**: Consider Stan GPU backends for larger datasets
2. **Variational Inference**: Implement ADVI for approximate inference where appropriate
3. **Model Reduction**: Explore dimension reduction techniques for high-dimensional cases
4. **Parallel Computing**: Leverage within-chain parallelization for large problems

### Monitoring:
- **Performance Profiling**: Regular benchmarking of model execution times
- **Memory Monitoring**: Track memory usage patterns for optimization opportunities
- **Convergence Diagnostics**: Automated monitoring of MCMC diagnostics

## Summary

These changes rewrite the covariance code of the six `STAN/WK2/` models for
speed, and give `WK_simulation_study.Rmd` longer runs for the individual models
and explicit `adapt_delta`/`max_treedepth` settings for all four. With the
2026-09-23 fixes, the rewritten functions compute the same values as upstream
apart from the `1e-9` jitter. The reported speed-ups, and convergence under the
new settings, have not been re-measured.
