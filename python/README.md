# Python WK2 Independent Model Port

This folder contains a scoped Python/PyMC port of the two independent WK2 Stan
models:

- `STAN/WK2/WK2_nodelta.stan`
- `STAN/WK2/WK2_delta.stan`

The port is intentionally split into deterministic NumPy math and optional PyMC
model builders:

- `wk2_pymc/kernels.py` implements the Stan mean vector, covariance matrices,
  Cholesky helper, and multivariate-normal log density.
- `wk2_pymc/exact.py` precomputes fixed time-difference arrays for exact dense
  PyMC variants that keep the same GP likelihood with a smaller graph.
- `wk2_pymc/fitc.py` implements efficient FITC sparse-GP algebra for the same
  PI-prior kernels without constructing the dense `N x N` FITC covariance.
- `wk2_pymc/models.py` builds PyMC models with priors and bounds matching the
  Stan files, including exact-fast and fixed-inducing FITC model builders.
- `validate_wk2_independent.py` validates the vectorized NumPy implementation
  against loop-form references for the Stan equations.
- `validate_wk2_fitc.py` validates the efficient FITC log density against a
  dense FITC covariance and checks exact recovery when every observation is an
  inducing point.
- `validate_wk2_exact_fast.py` validates exact-fast PyMC builders against the
  existing exact `MvNormal` builders at the same initial point.
- `validate_wk2_claude_exact_fast.py` applies the same check to the
  efficiency-tuned `wk2_pymc_claude` builders used by the notebooks.
- `benchmark_wk2_exact_fast.py` compares reference and exact-fast independent
  builders on the repository blood-flow WK3 simulation without using
  approximations.

Run the deterministic validation from the repository root:

```bash
python3 python/validate_wk2_independent.py
python3 python/validate_wk2_exact_fast.py
python3 python/validate_wk2_claude_exact_fast.py
python3 python/validate_wk2_fitc.py
```

To build the PyMC models or sample from them, install:

```bash
python3 -m pip install -r python/requirements.txt
```

On macOS with Homebrew OpenBLAS installed, `wk2_pymc` and `wk2_pymc_claude`
automatically set PyTensor's `blas__ldflags` to:

```text
-L/opt/homebrew/opt/openblas/lib -lopenblas
```

This avoids PyTensor's slow NumPy C-API BLAS fallback. To disable the automatic
configuration, set `WK2_PYMC_AUTO_BLAS=0` before importing the package. If you
sample several chains in parallel, benchmark `OPENBLAS_NUM_THREADS=1` versus a
small value like `2` or `4`; the best setting depends on chain count and data
size.

Direct `.rds` loading is optional and may require extra system compression
headers on macOS:

```bash
python3 -m pip install -r python/requirements-rds.txt
```

Then rerun validation and require PyMC model construction:

```bash
python3 python/validate_wk2_independent.py --require-pymc
```

For FITC PyMC graph construction in restricted environments, use writable cache
directories:

```bash
MPLCONFIGDIR=/private/tmp/matplotlib \
PYTENSOR_FLAGS=base_compiledir=/private/tmp/pytensor \
python3 python/validate_wk2_fitc.py --require-pymc
```

The FITC builders use the mathematically correct Cholesky determinant term by
default. Pass `stan_cholesky_logdet=True` to mirror the Section 7 Stan files'
determinant convention exactly when doing a direct R/Stan comparison.

The hierarchical model builders can be smoke-tested with:

```bash
python3 python/validate_wk2_hierarchical.py
```

For an exact dense-GP timing baseline against the notebook package:

```bash
MPLCONFIGDIR=/private/tmp/matplotlib \
PYTENSOR_FLAGS=base_compiledir=/private/tmp/pytensor \
python3 python/benchmark_wk2_exact_fast.py --n-eval 20
```

## Interactive notebooks

Install the notebook dependencies from the repository root:

```bash
python3 -m pip install -r python/requirements-notebooks.txt
```

Then start Jupyter:

```bash
jupyter lab python/notebooks
```

The notebooks are:

- `python/notebooks/01_pi_wk2_nodelta_simulated_pymc.ipynb`
- `python/notebooks/02_pi_wk2_delta_simulated_pymc.ipynb`
- `python/notebooks/03_pi_wk2_hierarchical_simulated_pymc.ipynb`

Both notebooks use widget sliders for simulated-data exploration. PyMC sampling
is disabled by default; set `RUN_SAMPLER = True` in the sampling cell when you
want to run NUTS.

The notebook simulations load `Data/Inflow_time.rds`, apply the same `0.95`
flow scaling used in `WK_simulation_study.Rmd`, and generate realistic pressure
curves with the Python port of `WK_numerical_simulators/WK2and3_sim_fn.R`.
