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
data/            the inputs and the saved posterior draws, with their provenance and terms of use
stan/            the Stan models: toy/, wk2/, wk2_periodic/ (Sections 5 and 6) and amortized/ (Section 7)
src/hiercal/     the Python package: running Stan, R-compatible random numbers, the Windkessel simulators,
                 scores, figures and the amortized two-stage scheme (amortized.py)
notebooks/       one notebook per study of the paper
scripts/         the sensitivity analysis of Appendix SM8, Figure 1, and the smoke test
results/         the results that the tables and figures are made from:
                   case_studies/ (Sections 5 and 6), amortized/ (Section 7), sensitivity/ (Appendix SM8)
figures/         the figures of the paper and the supplement, as pdf and png
Makefile         the targets that reproduce the paper (make help)
```

## Installation

The results were computed with Python 3.12, CmdStan 2.32.2 and, for the amortized scheme, PyTorch 2.14 on NVIDIA
RTX 3090 GPUs.

```bash
python -m venv .venv
source .venv/bin/activate
make install        # pip install -e ".[amortized,notebooks]" and CmdStan 2.32.2
make smoke          # a one-minute check of the installation
```

`requirements-lock.txt` pins the exact versions of that environment:
`pip install -r requirements-lock.txt && pip install -e . --no-deps`. CmdStan is looked for in `~/.cmdstan` or in the
folder given by the environment variable `CMDSTAN`, and the Stan models are compiled on first use into `.stan_build/`.

Sections 5 and 6 and Appendices SM3–SM6 run on CPUs. Section 7 and Appendix SM8 need a CUDA GPU; the notebooks use
every GPU they find, and one is enough. The figures use the paper's typeface, Latin Modern, when a TeX installation
with its OpenType files (TinyTeX) is found, and DejaVu otherwise.

## Reproducing the paper

`make tables` rebuilds Tables 2, SM4, SM5 and SM13–SM15 and Figure 6 from the stored results in seconds; Tables 3
and 4 are shown in the stored outputs of their notebooks. The other targets recompute the results; `make help` lists them. Each target runs its
notebooks in place, so their outputs, results and figures are replaced by the new run. The Stan fits use the seeds of
the paper, so reruns reproduce its numbers up to Monte Carlo error. The run times below are those of a 48-core Intel
Xeon E5-2680 v3 and, where a GPU is used, RTX 3090s.

| Paper | Notebook or script | `make` | Run time |
|---|---|---|---:|
| Figures 2 and 3, Table 3 (toy example) | `toy_paper_code.ipynb` | `toy` | 1 min |
| Figures SM1 and SM2, scores for Table 2 | `toy_appendix.ipynb` | `toy` | 5 min |
| Table 3 (WK simulation), draws in `results/case_studies/post_wk2_sim.pkl` | `WK_simulation_study.ipynb` | `wk-sim` | 7 min |
| Figures 4, 5 and SM3–SM6, scores for Tables 2 and SM4 | `WK_simulation_study_appendix.ipynb` | `wk-sim` | 1 min |
| Section 6 and Table 3 (real data) | `WK_real_data.ipynb` | `real` | 7 min |
| Figures SM7–SM9, scores for Tables 2 and SM4 | `WK_real_data_predictions.ipynb` | `real` | < 1 min |
| Figure SM10 (100 individuals) | `large_scale_exp.ipynb` | `large-scale` | 9 min |
| Tables 2 and SM4 (prediction scores) | `prediction_scores.ipynb` | `scores` | seconds |
| Table SM5 (MCMC diagnostics) | `python -m hiercal.diagnostics_table` | `diagnostics` | seconds |
| Table 4, Figure 6a, Appendix SM7.4 (the reference run and NUTS) | `WK_amortized_paper_prior.ipynb` | `amortized` | 2 h 40 min |
| Appendix SM7.5, Table SM10 (two further runs) | `WK_amortized_replicates.ipynb` | `amortized` | 20 min |
| Figure 7, Table SM11 (500 individuals) | `WK_amortized_population_size.ipynb` | `amortized` | 20 min |
| Figure 6 | `WK_amortized_figure.ipynb` | `amortized` | seconds |
| Appendix SM7.6, Table SM12 (HMC at up to 50 individuals) | `WK_hierarchical_scaling.ipynb` | `hmc-scaling` | 1 h 25 min |
| Appendix SM8, Tables SM13–SM15 | `scripts/atau_sensitivity.py` | `sensitivity` | 1 h 30 min |
| Figure 1 | `scripts/make_model_overview.py` | `figure1` | seconds |

Order matters in two places: `WK_simulation_study.ipynb` writes the draws that its appendix notebook reads, and the
three notebooks that save prediction scores run before `prediction_scores.ipynb`. The `case-studies` target runs them
in that order.

The real-data figures (Figures SM7–SM9) and the real-data row of Table 3 come from the paper's saved posterior draws,
`data/post_wk2_trial.rds`. `WK_real_data.ipynb` refits the same models and compares its reductions with them.

**The amortized notebooks and stored results.** `WK_amortized_paper_prior.ipynb` trains the flow and runs NUTS with
`REUSE = False`, its setting here, and loads `results/amortized/flow_wk2_delta_range6.pt` and
`nuts_paper_prior_{15,50}.npz` with `REUSE = True`. `WK_amortized_replicates.ipynb` and
`WK_amortized_population_size.ipynb` load their stored fits with `REUSE = True`, their setting here; set it to
`False` to refit. The flow's proposals use the GPU's random state, so refits agree with the stored fits up to Monte
Carlo error. The sensitivity script stores the results of its parts in `results/sensitivity/`, except the stage-1
draws (about 100 MB), which `--part stage1` writes again.

## Data

The data are described in `data/README.md`. The real data come from a pilot randomized controlled trial approved by
REK Midt, the Regional Committee for Medical and Health Research Ethics of Central Norway, and registered on
ClinicalTrials.gov (NCT04151537). They are anonymized, and they are provided to reproduce and verify the results of
the paper; see `data/README.md` for the terms of use.

## History

The code started as R notebooks with rstan. Those notebooks, the original Stan models (`STAN/`) and earlier
experiments are in the history of this repository, before the release `v1.0-juq-submission`.

## Citation and license

`CITATION.cff` gives the citation. The code is under the MIT license (`LICENSE`); the trial data are not, see
`data/README.md`.
