# Amortized inference across subjects — design note

*2026-09-25: superseded by [AMORTIZATION_SCALING.md](AMORTIZATION_SCALING.md) and the implementation in
`python/experiments/`; kept as the record of the single-subject design (`amortized/`, which needs `sbi`).*

Goal: learn **one** inference network `q_η(φ_s | D_s)` that maps a single
subject's data `D_s = (tP, tI, yP, yI)` to an approximate posterior over that
subject's WK2 parameters `φ_s`, trained once and reused per subject with a
forward pass — instead of re-running NUTS for every new subject/population.

This builds directly on [CONJUGACY.md](CONJUGACY.md): the conjugacy map tells us
which parts of `φ_s` to *learn* and which to handle in closed form.

---

## 1. The per-subject inference problem

```
φ_s = (R, C, rho, alpha, mu_wk2, sigmaP, sigmaI [, rho_d, alpha_d])   # delta adds the last two
y_s | φ_s  ~  N( μ(mu_wk2, R),  K(φ_s) )                              # the WK2 PI-GP likelihood
```

**Key simplification in this repo's setup:** the observation times come from the
shared inflow grid (`_r_round_linspace_indices`), so `tP, tI` are *identical*
across subjects — only `yP, yI` vary. So `D_s` reduces to a **fixed-length**
vector `(yP, yI) ∈ R^n`, `n = nP + nI` (here 24 + 28 = 52), with the times as
known constant features. That makes the encoder simple (an MLP); we only need a
permutation-invariant set encoder (DeepSets/transformer) if we later move to
real data with per-subject varying times.

---

## 2. Two method families

**A. Amortized VI** — encoder + ELBO with the *exact* GP likelihood.
Train `q_η(φ|D)` to maximize `E_D[ ELBO(D) ]`, where each ELBO uses the closed-
form GP log-density we already have (`pt.linalg.cholesky` path).
- Pros: uses the true WK2 likelihood (no simulation bias); stays inside the
  exact Bayesian model; composes with the hierarchical prior; Rao-Blackwellizes
  cleanly (§4).
- Cons: each step needs the differentiable `n×n` Cholesky (fine at `n≈50`);
  mode-seeking (mass-covering only with care); needs a reparameterizable `q`.

**B. NPE / SBI** — simulation-based neural posterior estimation.
Simulate `{(φ^i, y^i)}`, train a conditional normalizing flow `q_η(φ|D)` by
maximizing `Σ_i log q_η(φ^i | D^i)`.
- Pros: turnkey via the `sbi` toolkit; calibrated posteriors with SBC tooling;
  works with **either** the WK2 likelihood **or** the WK3 simulator — so it
  directly supports the fidelity-gap study (train on WK3 truth, infer WK2 `φ`);
  forward-only at test.
- Cons: amortized only over the training prior's support; needs many
  simulations; correctness hinges on prior coverage.

Both are genuinely "amortized across subjects." NPE is the more standard route
and the better fit for *using the WK3 simulator*; Amortized VI is the more
*principled-within-the-WK2-model* route and reuses the existing pytensor kernels.

---

## 3. Conjugacy-structured (hybrid) target — recommended either way

From CONJUGACY.md §1b, `mu_wk2` has an **exact Gaussian conditional** given
`(R, K)`. So don't make the network learn it:

```
network / flow  →  posterior over the HARD block:  R, C, rho, alpha, sigmaP, sigmaI [, rho_d, alpha_d]
closed form     →  mu_wk2 | (R, K), y  ~  N(m1, s1²)   # Rao-Blackwellized
```

This shrinks the learning target by one (well-identified) dimension, injects the
physics structure, and treats the linear mean exactly. Optionally fold the same
trick onto `sigmaP²/sigmaI²` under latent augmentation, though that's lower
priority.

---

## 4. Training data and prior

- **Validation track (do first):** simulate `y` from the **WK2 PI-GP** at
  `φ ~ prior`. NPE/VI should then recover the **WK2 NUTS posterior** — an
  apples-to-apples correctness check against the existing samplers.
- **Application track:** simulate pressure from the **WK3 simulator**
  (`simulate_wk3_observations_from_inflow`) + noise, infer WK2 `φ`. This is the
  paper's low-vs-high fidelity setting.
- **Prior:** either the hierarchical population marginal (draw `ψ`, then `φ_s`)
  or a broad box prior over the existing bounds (`R,C∈[0.5,3]`, etc.). Match the
  prior to the population the network must generalize over.

---

## 5. Evaluation (non-negotiable for amortized posteriors)

1. **SBC** (simulation-based calibration): rank statistics uniform ⇒ calibrated.
2. **Vs-NUTS accuracy** on held-out subjects: credible-interval coverage and
   posterior mean error for `R, C` (the parameters of interest).
3. **Amortization payoff:** one-off train cost vs per-subject inference time
   (ms forward pass) vs NUTS (minutes) → break-even subject count.

---

## 6. Dependencies

Current env: `numpy, scipy, pymc, pytensor, arviz, nutpie, numba` — **no NN
framework.** Options:
- **PyTorch + `sbi`** — turnkey NPE + SBC; one pip install (arm64 wheel).
- **PyTorch, hand-rolled** — small MLP encoder + diagonal-Gaussian or a compact
  flow (~150–250 lines); minimal deps, full control.
- **JAX** (flax/equinox) — fast, but a heavier setup and no `sbi` equivalent
  out of the box.

---

## 7. Phased implementation plan

- **P1 — generative core:** per-subject prior sampler + simulator wrappers
  (reuse `wk2_pymc_claude` kernels / `simulation` / `windkessel`); emit fixed-dim
  `(yP, yI)` with known times.
- **P2 — dataset:** generate the WK2-likelihood training/val sets.
- **P3 — model + training:** encoder + posterior (NPE flow *or* Gaussian VI),
  training loop, checkpointing.
- **P4 — hybrid:** Rao-Blackwellized `mu_wk2` (§3).
- **P5 — eval:** SBC + vs-NUTS + timing.
- **P6 — application:** WK3 training track; DeepSets encoder if/when times vary.

Lands as a sibling subpackage, e.g. `wk2_pymc_claude/amortized/` (or a separate
`wk2_amortized/`), kept independent of the PyMC builders.

---

## 8. Open decisions (carried into the next step)

1. **Method family:** NPE/SBI vs amortized VI.
2. **Framework / dependency:** PyTorch + sbi, PyTorch hand-rolled, or JAX.
3. **Target:** full `φ_s` vs conjugacy-hybrid (recommend **hybrid**).
4. **Training simulator:** WK2-likelihood first (validation), WK3 after
   (application) — recommend **both, in that order**.
