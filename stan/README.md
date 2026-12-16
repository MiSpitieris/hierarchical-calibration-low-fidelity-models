# Stan models

The Stan models of the paper, run with CmdStan 2.32 through `src/hiercal/stan_runner.py` (the case studies) and
`src/hiercal/amortized.py` (the NUTS references of Section 7).

| Folder | Models | Used in |
|---|---|---|
| `toy/` | the toy example | Section 5.1, Appendices SM3 and SM5 |
| `wk2/` | WK2 with physics-informed priors, squared exponential kernels | Section 5.2, Appendices SM4.3 and SM7.6 |
| `wk2_periodic/` | the same with periodic kernels | Section 6, Appendix SM4.4 |
| `amortized/` | the hierarchical and the individual model of Section 7, with the shared WK2 functions | Section 7, Appendix SM7 |

The four fitting programs of each case-study folder are the four models of Table 1: `*nodelta*` (individual, no δ),
`*_delta*` (individual), `*common_delta*` (hierarchical, common δ) and `*shared_delta*` (hierarchical δ). The `*_pred`
programs make the predictions from the posterior draws.

These are faster versions of the models of the paper's original R code (folder `STAN/` in the history of this
repository), with the same data, parameters, priors and outputs. They compute the data-only terms once, evaluate
repeated time points once and use Stan's built-in kernels where possible; the time per gradient is 1.7 to 4.6 times
lower. They also run on Stan 2.33 and later.

The WK prediction programs differ from the originals in two ways, and Table 2 uses the corrected versions:

- they condition on y − μ, with μ = [μ_wk2; μ_wk2 / R] the prior mean of the fitted model, and add μ back at the test
  points (Appendix SM1.2), so they take the posterior draws of `mu_wk2` as data. The originals left μ out;
- the periodic programs predict the flow at the flow test times `tI_pred`. The originals used the pressure test times.
