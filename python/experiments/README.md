# Experiments beyond the paper

Notebooks that go beyond the paper's experiments. Like
[`../paper_notebooks_optimized/`](../paper_notebooks_optimized/README.md), they
use the helper modules in [`../paper_notebooks/`](../paper_notebooks/README.md),
so the setup described there applies (CmdStan 2.32).

| Notebook | Question |
|---|---|
| [`WK_hierarchical_scaling.ipynb`](WK_hierarchical_scaling.ipynb) | Does HMC stay practical for the paper's two hierarchical WK models as the number of individuals grows from 9 to 50? |
| [`WK_amortized_two_stage.ipynb`](WK_amortized_two_stage.ipynb) | Can the hierarchical WK model with discrepancy be fitted with amortized inference, exactly, and what happens to coverage of the physical values once the population prior can learn a small spread? |
| [`WK_amortized_coverage.ipynb`](WK_amortized_coverage.ipynb) | Do the amortized intervals have their nominal coverage on data simulated from the model itself, why do the WK3 posteriors miss the physical values (and θ*), and which fixes restore coverage: a realistic fixed τ, a weakly informed τ prior, anchor individuals, a realistic τ together with anchors, or the spread and the bias both learned from anchors? |
| [`WK_flow_matching.ipynb`](WK_flow_matching.ipynb) | Is flow matching (FMPE) a better stage-1 proposal than the spline flow once the cost of its densities is counted, used directly or through a Student-t kernel mixture on its draws? |

The amortized notebook follows the plan in
[`../wk2_pymc_claude/AMORTIZATION_SCALING.md`](../wk2_pymc_claude/AMORTIZATION_SCALING.md)
and needs an NVIDIA GPU (the coverage notebook uses all of them) and a few more packages:

```bash
.venv/bin/pip install -r python/experiments/requirements.txt
```

## Files

- `wk_amortized.py`: the amortized pipeline. It has the WK2 PI-GP model with
  discrepancy in PyTorch (prior, simulator, exact likelihood), the flow, stage 1
  (importance sampling with Pareto k̂ and adaptive refinement), stage 2 (collapsed
  and Gibbs versions) and `fit_population`, which runs the whole thing. The collapsed stage 2 runs
  until the rank-normalized R-hat is below 1.01 and the bulk and tail ESS are at least 400. The module also has:
  - `anchor_population` and `anchor_correct`: learn the population spread and the bias of the
    population centre from anchor individuals with measured values. Stage 2 takes the spread as given
    (a cut prior on τ).
  - `sample_hierarchical`: populations simulated from the model.
  - `run_jobs`: parallel fits, one per GPU.
- `wk_flow_matching.py`: flow matching posterior estimation (`FMEstimator`, `train_fm`), with the interface
  that stage 1 uses. Its densities come from an ODE with the exact divergence. `KernelProposal` turns the
  draws of any estimator into a Student-t kernel mixture with an exact, cheap density.
- `stan/`: the same models in Stan, for the NUTS references.
  - `wk2_individual_p1.stan`: one individual under the broad prior p1: the paper's individual
    priors, with μ_wk2 ~ N(110, 30²) in place of the data-dependent N(mean(y_P), 20²).
  - `wk2_hierarchical.stan`: the hierarchical model, with the corrected
    population prior (logit-normal R and C, log-normal discrepancy
    hyperparameters, separate noise levels for each individual).
  - `wk2_pigp.stanfunctions`: the shared kernel.
  - They compile into the git-ignored `.stan_build/`.
- `results/flow_wk2_delta.pt`: the trained flow (30 epochs), loaded by the coverage notebook instead of
  training again.
- `results/fmpe_wk2_delta.pt`: the flow-matching estimator trained by `WK_flow_matching.ipynb`.
- `results/nuts_hierarchical_50.npz`: stored NUTS draws of `wk2_hierarchical.stan`
  for the 50 individuals. That run takes about 105 minutes; the notebook can
  redo it (`RUN_NUTS_50`).
