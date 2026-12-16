# Hierarchical calibration of low-fidelity models

Code and data to reproduce the results of the paper

> M. Spitieris and I. Steinsland, *Hierarchical Bayesian Calibration of Low-Fidelity Models with Physics-Informed
> Gaussian Process Priors*, submitted to the SIAM/ASA Journal on Uncertainty Quantification.

The paper calibrates a low-fidelity physical model for a population of related individuals. Each individual has its
own physical parameters and its own Gaussian process discrepancy, and the individuals share information through
population priors. The physical model is either evaluated directly (the toy example) or encoded in a physics-informed
Gaussian process prior (the Windkessel models of the cardiovascular system). For large populations, an amortized
two-stage scheme replaces joint Hamiltonian Monte Carlo.

## Contents

```
Data/                              input data and saved posterior draws (see Data below)
STAN_optimized/                    the Stan models of Sections 5 and 6 (see STAN_optimized/README.md)
python/
  paper_notebooks/                 helper modules: running Stan, R-compatible random numbers, the Windkessel
                                   simulators, scores, figures and the diagnostics table
  paper_notebooks_optimized/       the notebooks of Sections 5 and 6 and Appendices SM3-SM6
    results/                       saved draws, scores and diagnostics written by the notebooks
    figures/                       the figures, as pdf and png
  experiments/                     the amortized two-stage scheme (Section 7, Appendices SM7 and SM8)
    wk_amortized.py                the scheme: flow, importance sampling, stage 2, focusing
    atau_sensitivity.py            the sensitivity analysis of Appendix SM8
    stan/                          the Stan models of the NUTS references
    results/                       the trained flow, NUTS references and stored fits
  figures/make_model_overview.py   Figure 1
requirements.txt
```

## Installation

The code was run with Python 3.12, CmdStan 2.32.2 and, for the amortized scheme, PyTorch 2.14 on an NVIDIA RTX 3090.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.32.2')"
```

`python/paper_notebooks/stan_runner.py` looks for CmdStan 2.32 in `~/.cmdstan` or in the folder given by the
environment variable `CMDSTAN`. Stan models are compiled on first use into `.stan_build/` folders, which git ignores.

Sections 5 and 6 and Appendices SM3–SM6 run on CPUs only. Section 7 and Appendix SM8 need a CUDA GPU for the
normalizing flow and the two stages; the notebooks use every GPU they find, and one is enough.

The figures use the paper's typeface, Latin Modern, when a TeX installation with its OpenType files is found
(TinyTeX), and DejaVu otherwise.

## Reproducing the paper

Start Jupyter in the repository root or in the notebook's folder; the notebooks find the repository from either. The
run times are those of a 48-core Intel Xeon E5-2680 v3 and, where a GPU is used, NVIDIA RTX 3090s.

### Sections 5 and 6, Appendices SM3–SM6 (`python/paper_notebooks_optimized/`)

| Paper | Notebook | Run time |
|---|---|---:|
| Figures 2 and 3, Table 3 (toy example) | `toy_paper_code.ipynb` | 1 min |
| Figures SM1 and SM2, scores for Table 2 | `toy_appendix.ipynb` | 5 min |
| Table 3 (WK simulation); writes `results/post_wk2_sim.pkl` | `WK_simulation_study.ipynb` | 7 min |
| Figures 4 and 5, Figures SM3–SM6, scores for Table 2 and Table SM4 | `WK_simulation_study_appendix.ipynb` | 1 min |
| Section 6 and Table 3 (real data) | `WK_real_data.ipynb` | 7 min |
| Figures SM7–SM9, scores for Table 2 and Table SM4 | `WK_real_data_predictions.ipynb` | < 1 min |
| Figure SM10 (100 individuals) | `large_scale_exp.ipynb` | 9 min |
| Table 2 and Table SM4 (prediction scores) | `prediction_scores.ipynb` | seconds |
| Table SM5 (MCMC diagnostics) | `python python/paper_notebooks/diagnostics_table.py` | seconds |

Run `WK_simulation_study.ipynb` before its appendix notebook, and the three notebooks that save scores before
`prediction_scores.ipynb`. Every notebook records the diagnostics of its fits in `results/diagnostics_<notebook>.csv`,
which `diagnostics_table.py` collects. The Stan fits use the seeds of the paper, so reruns reproduce the published
numbers up to Monte Carlo error.

The figures of the real data (Figures SM7–SM9) and the real-data row of Table 3 come from the paper's saved posterior
draws, `Data/post_wk2_trial.rds`. `WK_real_data.ipynb` refits the same models and compares its reductions with them.

### Section 7 and Appendix SM7 (`python/experiments/`)

| Paper | Notebook | Run time |
|---|---|---:|
| Table 4, times of Figure 6a, Appendix SM7.4 (the reference run and NUTS at M = 15 and 50) | `WK_amortized_paper_prior.ipynb` | 2 h 40 min (1 GPU) |
| Appendix SM7.5, Table SM10 (two further runs, Monte Carlo error) | `WK_amortized_replicates.ipynb` | 20 min (4 GPUs) |
| Figure 7, Table SM11 (M = 500) | `WK_amortized_population_size.ipynb` | 20 min (3 GPUs) |
| Figure 6 | `WK_amortized_figure.ipynb` | seconds |
| Appendix SM7.6, Table SM12 (HMC at up to 50 individuals) | `WK_hierarchical_scaling.ipynb` | 1 h 25 min |

The stored results in `python/experiments/results/` let the notebooks skip the expensive parts:

- `WK_amortized_paper_prior.ipynb` trains the flow and runs NUTS when `REUSE = False`, as in the run of the paper,
  and loads `flow_wk2_delta_range6.pt` and `nuts_paper_prior_{15,50}.npz` when `REUSE = True`.
- `WK_amortized_replicates.ipynb` and `WK_amortized_population_size.ipynb` load their stored fits
  (`amortized_replicates.pkl`, `amortized_population_size.pkl`) when `REUSE = True`, their setting here.

The flow's proposals use the GPU's random state, so reruns of the amortized fits agree with the stored ones up to
Monte Carlo error.

### Appendix SM8: sensitivity to the lower bound of the population spread

```bash
python python/experiments/atau_sensitivity.py --part case     # the case studies with NUTS, 10 min on CPUs
python python/experiments/atau_sensitivity.py --part stage1   # the reference run for M = 15, 50, 500, 20 min on GPUs
python python/experiments/atau_sensitivity.py --part stage2   # stage 2 for every bound, about 1 GPU-hour
python python/experiments/atau_sensitivity.py --part tables   # Tables SM13-SM15, in results/atau_tables.md
```

The results of the first three parts are stored (`results/atau_*.pkl`), so `--part tables` runs on its own. The
stage-1 draws of the second part (about 100 MB) are not stored; `--part stage1` writes them again.

### Figure 1

```bash
python python/figures/make_model_overview.py   # writes python/figures/model_overview.tex
cd python/figures && pdflatex model_overview.tex
```

## Data

| File | Content |
|---|---|
| `data_trial.rds`, `test_data.rds` | the real data of Section 6: finger pressure and aortic flow of eight participants over two cardiac cycles, and the held-out third cycle |
| `Inflow_time.rds` | the measured inflow and its time grid, used to simulate the Windkessel data |
| `post_wk2_trial.rds` | the paper's posterior draws of the four models for the real data |
| `post_wk2.rds` | the posterior draws of the first version of the paper for the WK simulation, with its data |
| `reduction_*.rds`, `rmse_*.rds` | the numbers of the first version of the paper, which the notebooks print for comparison |

The real data come from a pilot randomized controlled trial approved by REK Midt, the Regional Committee for Medical
and Health Research Ethics of Central Norway, and registered on ClinicalTrials.gov (NCT04151537). They are
anonymized.

## History

The code started as R notebooks with rstan. Those notebooks, the original Stan models (`STAN/`) and earlier
experiments are in the history of this repository, before the commit that reduced it to the code of the paper.

## License

MIT, see `LICENSE`.
