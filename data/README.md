# Data

The inputs of the paper and the posterior draws of its original R code, as R `.rds` files. The notebooks read them
with `hiercal.rcompat.read_rds`.

| File | Content | Used in |
|---|---|---|
| `data_trial.rds` | the real data: finger blood pressure (24 points) and aortic blood flow (28 points) over two cardiac cycles for eight participants, with their known heart periods | Section 6 |
| `test_data.rds` | the held-out third cardiac cycle of the same participants | Section 6, Table 2 |
| `post_wk2_trial.rds` | the posterior draws of the four models for the real data, with their data | Section 6, Table 3, Figures SM7–SM9 |
| `Inflow_time.rds` | the measured inflow and its time grid, used to simulate the Windkessel data | Sections 5.2 and 7 |
| `post_wk2.rds` | the posterior draws of the first version of the paper for the WK simulation, with its data | checks in `WK_simulation_study.ipynb` |
| `reduction_*.rds`, `rmse_*.rds` | the numbers of the first version of the paper, printed by the notebooks for comparison | checks |

## Provenance of the real data

The real data come from a pilot randomized controlled trial approved by REK Midt, the Regional Committee for Medical
and Health Research Ethics of Central Norway, and registered on ClinicalTrials.gov (NCT04151537). They are
anonymized.

## Terms of use

The data in this folder that come from the trial (`data_trial.rds`, `test_data.rds` and `post_wk2_trial.rds`) are
**not** covered by the MIT license of the code. They are provided so that the results of the paper can be reproduced
and verified, and they may be used for that purpose. Any other use, including any attempt to identify the
participants, requires the permission of the authors.
