# `wk2_pymc_claude` — efficiency-tuned WK2 PyMC port

A drop-in companion to [`wk2_pymc`](../wk2_pymc) with the same priors, bounds,
data classes, and builder signatures. **Only the computation changes — the
posterior does not.** Equivalence is checked numerically (see below).

## What changed and why

### 1. Vectorized hierarchical likelihood (the main win)
`_add_population_likelihoods` no longer loops over subjects building `Ns`
separate `MvNormal`s and `Ns` separate Cholesky ops. It now builds one batched
`(Ns, n, n)` covariance, takes a **single batched Cholesky**, and evaluates one
batched `MvNormal`. The total log density is identical (sum over subjects); the
graph is much smaller, which speeds compilation and gradient evaluation and
scales far better as `Ns` grows. The only observable difference is the observed
node is named `y` instead of `y_1 … y_Ns`.

### 2. `set_subtensor` delta blocks
`_wk2_cov_delta_pt` / `_wk2_cross_cov_delta_pt` add the pressure-discrepancy
block in place with `pt.set_subtensor` instead of slicing the assembled matrix
into four blocks and re-concatenating. Fewer graph nodes, same values.

### 3. `sample()` helper — and an honest backend benchmark
`sampling.sample()` wraps `pm.sample` with sensible defaults and a selectable
NUTS backend:

```python
from wk2_pymc_claude import build_wk2_common_delta_hierarchical_model, sample

model = build_wk2_common_delta_hierarchical_model(population, jitter=1e-6)
idata = sample(model, draws=300, tune=300, chains=2, target_accept=0.95)
# nuts_sampler="pymc" by default; pass "nutpie"/"numpyro"/"blackjax" or "auto".
```

I originally expected a compiled backend (`nutpie`) to be a large speedup. **The
benchmark disproved that for these models**, so `sample()` defaults to `"pymc"`:

| backend (nodelta, 250 tune + 250 draws, 2 chains) | wall time | max r̂ | min ESS |
|---|---|---|---|
| **pymc** (`ta=0.90`) | 219 s | **1.02** | **310** |
| nutpie (`ta=0.90`) | 366 s | 2.94 | 2 |
| nutpie (`ta=0.95`) | 381 s | 2.88 | 2 |

At this size nutpie was both slower (compile + per-draw overhead isn't amortized)
and mixed far worse — its chains settled in different basins of the ridged
`alpha`/`sigma` posterior, and raising `target_accept` didn't help. Compiled
backends stay available as an explicit opt-in (and may help as the models scale
up), but check `r_hat`/`ess` before trusting them. Detection only reports a
backend when its compiler dependency (numba for nutpie, jax for the others) is
importable, so opting in never hard-crashes at sample time.

The NumPy reference modules (`kernels`, `fitc`, `exact`, `simulation`,
`windkessel`) are byte-for-byte copies of the original port.

### 4. PyTensor BLAS configuration
On macOS with Homebrew OpenBLAS available, the package configures PyTensor with:

```text
-L/opt/homebrew/opt/openblas/lib -lopenblas
```

This removes PyTensor's NumPy C-API BLAS fallback warning. In the current
notebook-scale dense GP benchmark this is backend hygiene rather than a decisive
speedup: cached delta gradients can improve, but first-time compilation is
slower and the no-discrepancy model is not consistently faster. Disable the
automatic configuration with `WK2_PYMC_AUTO_BLAS=0` when you want to compare
against PyTensor's default behavior.

## Not changed (deliberately)
- **FITC hierarchical likelihood** still loops per subject (Woodbury `Potential`
  terms are awkward to batch and were lower priority). Independent + dense paths
  get the wins above.
- **Priors / bounds / `mirror_stan_double_delta`** behavior is preserved exactly.
  The flag defaults to `False`, matching `WK2_shared_delta.stan`; `True`
  reproduces the double-counted discrepancy block that file had before
  2026-09-23.

## Validation

From `python/`:

```bash
python3 validate_wk2_claude.py
```

This builds matching models from `wk2_pymc` and `wk2_pymc_claude` and checks the
log densities agree across several points in the shared parameter space.
Confirmed equivalent for the common-delta and shared-delta (both delta modes)
hierarchical models, plus the independent dense, delta-dense, and delta-FITC
models — worst relative difference ~1e-16 (machine epsilon). Gradients through
the batched Cholesky compile and are finite, so NUTS works unchanged.
