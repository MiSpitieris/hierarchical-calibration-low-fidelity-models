# Conjugacy in the WK2 physics-informed GP models

A reference note on where conjugate priors do and don't exist in these models —
for the **independent** models (`WK2_nodelta`, `WK2_delta`) and the
**hierarchical** models (`WK2_common_delta`, `WK2_shared_delta`). It applies to
both the `wk2_pymc` and `wk2_pymc_claude` builders (same priors).

The one-line answer: the kernel/physical hyperparameters are **never** conjugate
(that's intrinsic to GP marginal-likelihood inference), but several **mean and
variance parameters have closed-form conditional conjugacy** that you can
exploit in a Gibbs-within-HMC scheme — and that structure is exactly what's
worth knowing before discussing amortization.

---

## 0. Notation

For one subject the likelihood is the collapsed (marginal) GP:

```
y = [yP ; yI] ∈ R^n,   n = nP + nI
y ~ N( μ(mu_wk2, R),  K(θ) )
μ(mu_wk2, R) = mu_wk2 · v,     v = [ 1_{nP} ; (1/R) 1_{nI} ]
```

`K(θ)` is the physics-informed kernel built from
`θ = (rho, alpha, sigmaP, sigmaI, R, C[, rho_d, alpha_d])`. The noise enters as
`+sigmaP² I` / `+sigmaI² I` on the diagonal blocks; `alpha²` scales the PI
blocks; `R, C` appear inside the pressure–flow and flow–flow blocks (as `1/R`,
`1/R²`, `C`, `C²`); the discrepancy block adds `alpha_d² exp(-Δ²/rho_d²)` to the
pressure block.

A prior is **conjugate** for a parameter if the full conditional of that
parameter (everything else fixed) stays in the prior's family.

---

## 1. Independent models (`WK2_nodelta`, `WK2_delta`)

### 1a. No conjugacy on the marginal likelihood
The marginal likelihood depends on `rho, alpha, R, C, rho_d, alpha_d` only
through `K⁻¹` and `log det K`. These are non-exponential-family functions of
those parameters, so **no prior is conjugate** for:

```
rho, rho_d   (length scales)        — inside exp(-Δ²/rho²), and in K⁻¹, log det K
R, C         (physical parameters)  — nonlinear in K and in the mean
alpha, alpha_d (amplitudes)         — see 1c for the one special case
```

This is the standard GP-hyperparameter situation and the reason NUTS is used.

### 1b. Mean level `mu_wk2` → **Normal is conjugate** (the clean, free one)
The mean is *linear* in `mu_wk2` (`μ = mu_wk2 · v`). So with `R` and `K` fixed,
this is a one-coefficient linear-Gaussian model. For a prior
`mu_wk2 ~ N(m0, s0²)` the full conditional is exactly Normal:

```
s1² = 1 / ( vᵀ K⁻¹ v + 1/s0² )
m1  = s1² · ( vᵀ K⁻¹ y + m0/s0² )
mu_wk2 | y, R, K  ~  N(m1, s1²)
```

**Caveat in the current code:** `mu_wk2` uses a *truncated* Normal
(`TruncatedNormal(mean(yP), 20, [0,400])`). The truncation breaks exact
conjugacy. The data pin `mu_wk2` to ~80–110 mmHg, well inside the bounds, so
swapping to a plain `Normal` loses nothing practically and restores the
conjugate Gibbs update.

### 1c. Variances → **Inverse-Gamma, but only after restructuring**
- **Noise `sigmaP²`, `sigmaI²`:** not conjugate on the marginal likelihood
  (they sit inside the same `K` as the structured part). They *become*
  Inverse-Gamma conjugate under **latent-GP augmentation**:

  ```
  f | θ      ~ N(μ, K_latent)            # PI kernel WITHOUT the diagonal noise
  yP | fP    ~ N(fP, sigmaP² I)          # → sigmaP² | fP : Inverse-Gamma
  yI | fI    ~ N(fI, sigmaI² I)          # → sigmaI² | fI : Inverse-Gamma
  ```

  Cost: this adds the `n`-dim latent `f` to the state. For `n ≈ 50` that raises
  dimension and can hurt mixing more than the conjugate update helps.

- **Amplitude `alpha²`:** Inverse-Gamma conjugate *only* if it is a pure global
  scale on the whole structured covariance and the noise shares that scale
  (`y ~ N(μ, alpha²(C_corr + g·I))`). With independent noise (the actual model),
  this conjugacy is only approximate.

### 1d. `WK2_delta` adds nothing conjugate
`rho_d, alpha_d` enter `K` exactly like `rho, alpha` → no conjugacy. The
`set_subtensor` discrepancy block doesn't change this.

---

## 2. Hierarchical models (`WK2_common_delta`, `WK2_shared_delta`)

Two levels. **Level 1 (within-subject)** is identical to §1 for each subject
`s`: `y_s ~ N(μ_s, K_s)`, so the per-subject kernel/physical parameters
(`rho_s, alpha_s, R_s, C_s, …`) are **not** conjugate. The new opportunities are
all at **Level 2 (population)**.

### 2a. The population structure (from the code)
Non-centered parameterizations:

```
log rho_s   = log rho_m   + rho_s   · rho_tilde_s       rho_tilde   ~ Normal(0,1)
log alpha_s = log alpha_m + alpha_s · alpha_tilde_s     alpha_tilde ~ Normal(0,1)
R_s         = mu_R   + tau_R   · R_tilde_s              R_tilde     ~ HalfNormal(1)
C_s         = mu_C   + tau_C   · C_tilde_s              C_tilde     ~ HalfNormal(1)
mu_wk2_s    = mu_muWK2 + tau_muWK2 · mu_wk2_tilde_s     mu_wk2_tilde~ HalfNormal(1)
```

`WK2_shared_delta` adds the same **log-normal** hierarchy for `rho_d_s`,
`alpha_d_s`. `WK2_common_delta` keeps `rho_d, alpha_d` as **single shared
scalars** (top-level kernel params → nonlinear → no conjugacy).

### 2b. Population **location** → Normal-Normal conjugacy (log scale)
For the **log-normal** legs (`rho`, `alpha`, and in shared-delta `rho_d`,
`alpha_d`), the per-subject `log rho_s` are *Normal* random effects with mean
`log rho_m`. So conditional on the `{log rho_s}` and the group SD `rho_s`, the
**location `log rho_m` has a conjugate Normal full conditional** (standard
hierarchical-normal update on the log scale). Likewise `log alpha_m`.

> **Important code caveat:** `R_tilde, C_tilde, mu_wk2_tilde` are `HalfNormal`,
> not `Normal`. That makes `R_s = mu_R + tau_R·|z_s| ≥ mu_R` a *one-sided*
> hierarchy, so the clean Normal-Normal conjugacy for `mu_R, mu_C, mu_muWK2`
> does **not** hold as written. Only the log-normal legs (`rho`, `alpha`,
> `rho_d`, `alpha_d` in shared-delta) have the conjugate location structure.
> Switching `R_tilde/C_tilde/mu_wk2_tilde` to `Normal` would make `mu_R, mu_C,
> mu_muWK2` conjugate Normal locations too.

### 2c. Population **scale** → Inverse-Gamma conjugacy (with a caveat)
The group variances on the log scale (`rho_s²`, `alpha_s²`, and `tau_R²` etc.
for the Normal-tilde version) have **Inverse-Gamma** conjugate full conditionals
given the per-subject deviations:

```
rho_s² | {rho_tilde_s}  ~  Inverse-Gamma( a0 + Ns/2,  b0 + ½ Σ_s rho_tilde_s² )
```

> **Gelman (2006) caveat:** `InvGamma(ε, ε)` is conjugate but pathological as a
> prior for a *hierarchical SD*, especially with few groups (here `Ns = 3`). The
> code's `HalfNormal` on `rho_s, alpha_s, tau_R, …` is the recommended
> non-conjugate choice — keep it. Conjugacy here is a "could", not a "should".

### 2d. Hierarchical mean `mu_wk2` — conjugate at both levels (in principle)
`mu_wk2_s` is conditionally Normal at Level 1 (linear-Gaussian mean, §1b) and,
*if* its tilde were `Normal`, the `μ_muWK2 / τ_muWK2` layer is Normal-Normal /
Normal-Inverse-Gamma conjugate at Level 2. This is the single most exploitable
chain of conjugacy in the hierarchical models.

---

## 3. Summary table

| Parameter | Model(s) | Conjugate family | Holds when |
|---|---|---|---|
| `mu_wk2` | all | **Normal** | given `R`, `K`; drop the truncation (§1b) |
| `sigmaP²`, `sigmaI²` | all | **Inverse-Gamma** | only under latent-`f` augmentation (§1c) |
| `alpha²` | all | Inverse-Gamma | only as a clean global scale (§1c) |
| `rho, rho_d, R, C` | all | **none** | never — nonlinear in `K` (§1a) |
| `log rho_m`, `log alpha_m` | hierarchical | **Normal** location | log-normal legs (§2b) |
| `mu_R, mu_C, mu_muWK2` | hierarchical | Normal location | **only if** tildes are `Normal`, not HalfNormal (§2b) |
| group SDs (`rho_s`, `tau_R`, …) | hierarchical | Inverse-Gamma (variance) | conjugate but discouraged — Gelman (§2c) |

---

## 4. Practical guidance

- **Don't rewrite into a full conjugate Gibbs sampler.** The bottleneck is the
  `O(Ns · n³)` Cholesky, not the priors. NUTS handles the non-conjugate priors
  fine, and the latent-`f` augmentation needed for the `σ²` conjugacy *raises*
  dimension at small `n`.
- **The one genuinely free win** is the mean: untruncated `Normal` on `mu_wk2`
  (and Normal tildes for the hierarchical location), which gives exact Normal
  conditionals without changing the model's meaning.
- **Use conjugate-*family* priors that behave well under NUTS** (not Gibbs):
  `Normal` for locations, `InverseGamma` for low-level variance scales — but keep
  `HalfNormal`/half-t for hierarchical SDs (Gelman).

---

## 5. Why this matters for amortization (forward pointer)

The conjugacy map above is precisely the **partition you want before amortizing
inference**:

- **Closed-form / Rao-Blackwellizable block:** the mean (`mu_wk2`) and — under
  augmentation or with the right parameterization — the variance and
  population location/scale parameters. These have analytic conditionals, so an
  amortized scheme can integrate them out or update them exactly rather than
  learn them.
- **"Hard" block that an amortization network must actually learn:** the
  kernel/physical hyperparameters `rho, rho_d, R, C, alpha(, alpha_d)`, whose
  posterior has no closed form and carries the physics.

So a structured/amortized posterior (e.g. amortized VI or a neural conditional
density over `rho, R, C, …` combined with conjugate updates for the rest) is the
natural design — which is what we'll take up next.
