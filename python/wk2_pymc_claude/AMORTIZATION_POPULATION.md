# Keeping prior-predictive generalization *and* population adaptation

A design note on a parallel idea: once the **hierarchical model is fit with NUTS
on the actual data**, how do we fold the learned *population characteristics*
into the amortized network **without losing** the broad generalization that
comes from prior-predictive training?

Reads on top of [AMORTIZATION.md](AMORTIZATION.md) (the base amortized-NPE
design) and [CONJUGACY.md](CONJUGACY.md) (the `mu_wk2` hybrid).
[AMORTIZATION_SCALING.md](AMORTIZATION_SCALING.md) covers what this design leaves
open as the number of individuals grows, and proposes two additions.

---

## 1. The goal and the tension

- **Prior-predictive training** (sample `θ ~ prior`, `x ~ simulator`) gives a
  network that **generalizes**: it works across a wide range of inputs and new
  subjects, and is calibrated out of the box. But it spreads capacity over
  implausible regions, so it can be under-sharp and not tuned to the real
  population.
- **Population/posterior-focused training** gives a network that is **sharp and
  accurate in the real regime**, but is specialized — it risks overfitting the
  observed subjects and being unreliable on out-of-distribution / new subjects.

We want both. The governing principle:

> **Make the population characteristics an *input* to the network, not a
> retraining signal — and decouple *what posterior you target* (broad ⇒
> generalization) from *where you concentrate capacity/simulations* (population
> ⇒ adaptation).**

---

## 2. The correctness trap (why not just reuse the NUTS pairs)

NPE's objective needs pairs from the **joint** `p(θ,x) = p(θ)·p(x|θ)` — `θ` from
the prior, `x` freshly simulated. NUTS gives `{(x_s, θ_s^(m))}` with
`θ_s^(m) ~ p(θ|x_s)` at the **fixed, real** `x_s`. That is the *posterior*:

- its `θ`-marginal is `∝ Σ_s p(θ|x_s)`, **not** the prior;
- there are only `Ns` distinct `x` values.

Feeding these raw into the max-likelihood NPE loss biases the network and is
degenerate for learning a function of `x`. (Subtlety: `(x, θ~posterior)` *is* a
joint sample **iff** `x` came from the prior-predictive. Real `x_s` did not — so
their value is as **proposals / anchors / conditioning inputs**, never as raw
training targets.)

---

## 3. Primary route — condition on the population hyperparameters `ψ`

Train the flow as `q_φ(θ_s | x_s, ψ)` (instead of `q_φ(θ_s | x_s)`), where
`ψ = (rho_m, rho_s, alpha_m, alpha_s, mu_R, tau_R, mu_C, tau_C, mu_muWK2,
tau_muWK2, …)` are the hierarchical hyperparameters. Generate training data as:

```
ψ   ~ broad hyperprior     # spans MANY populations         → generalization
θ_s ~ p(θ_s | ψ)           # the hierarchical prior
x_s ~ simulator(θ_s)       # fresh data
```

At inference, plug in the population you actually have — the **NUTS posterior
over `ψ`** (the "population sample posterior statistics"):

- **generalization** is baked in (trained over a wide `ψ` range);
- **adaptation** happens by conditioning on the NUTS `ψ`, with **no retraining**;
- conditioning on **draws** from the `ψ`-posterior (not a point `ψ̂`) and mixing
  the per-draw posteriors **propagates population uncertainty** — proper
  hierarchical inference rather than overconfident empirical Bayes.

This is the across-subjects-correct form: `q(θ_s | x_s, ψ)`. It also defines a
clean **division of labor** — NUTS does the do-once, low-dimensional population
fit (`ψ`); the amortized net does the per-subject `θ_s` and is reused across all
current and future subjects. The `mu_wk2` conjugacy hybrid is unchanged (still
recovered analytically per draw).

---

## 4. Complementary routes (no re-architecture needed)

- **Defensive mixture prior.** Simulate from
  `λ·(broad prior) + (1−λ)·p(θ|ψ̂)`: the empirical part (from the NUTS fit) puts
  capacity where real subjects live; the broad part guarantees tail coverage so
  an off-population subject is still handled. Pair with **importance weights**
  `p_broad(θ)/q_mix(θ)` (or SNPE's atomic correction) so the *target* posterior
  stays the broad-prior one — generalization preserved in the objective,
  efficiency gained from the focus.
- **Pretrain-then-adapt (transfer learning).** Train broadly first, then
  fine-tune toward the population with an **anchor** (KL / elastic-weight
  regularization to the pretrained weights, small LR, early stopping) so the
  broad regime is not catastrophically forgotten. The anchor *is* the mechanism
  that preserves generalization.
- **Sequential NPE with retained breadth.** Focus the proposal on the population
  (NUTS posterior as proposal), but keep a fraction of broad-prior simulations
  each round so the network never forgets the broad regime; the atomic/IS
  correction keeps the target equal to the true broad-prior posterior.

All three are the same idea expressed three ways — **decouple the target
distribution (broad) from where capacity/simulations are concentrated
(population)** — via conditioning, reweighting, or regularization.

---

## 5. How you verify you kept *both*

- **SBC under the broad prior** → generalization survived (calibrated across the
  whole population range). If this degrades after focusing, you over-adapted.
- **vs-NUTS on real subjects** (at the fitted `ψ`) → adaptation works in the real
  regime. If this is loose, you under-adapted.
- **OOD / posterior-predictive check** → real `x` lies inside the (now
  population-focused) prior-predictive.

These two diagnostics are the dial between generalization and adaptation.

---

## 6. How it slots into the current code

- **`AmortizedWK2Spec` / `simulator`**: add a hyperprior over `ψ`; `sample_prior`
  draws `ψ → θ_s`; `simulate_batch` is otherwise unchanged. Emit `ψ` alongside
  `(θ, x)`.
- **`npe.train_npe`**: append `ψ` to the flow's conditioning context (concatenate
  to the `FCEmbedding` output, or embed `[x, ψ]`). Everything else — the
  `mu_wk2` recovery, `sbc`, `compare_to_nuts` — is unchanged.
- **Inference**: read a NUTS `idata`, draw `ψ` samples from its population
  posterior, and average `q_φ(θ_s | x_s, ψ)` over them.
- **Empirical-prior variant** (route 4): a `prior="empirical"` mode that sets the
  simulation prior to `p(θ|ψ̂)` (optionally mixed with the broad prior).

---

## 7. Caveats

- `ψ`-conditioning raises input dimension and training cost, and the embedding
  must handle `(x, ψ)` jointly.
- A point estimate `ψ̂` is overconfident; condition on `ψ`-posterior draws to
  propagate population uncertainty.
- Importance weights can be high-variance if the focused proposal is far from the
  broad prior — monitor effective sample size; prefer the atomic correction.
- None of this fixes **simulator misspecification** (the WK3-vs-WK2 / discrepancy
  gap): if the simulator regime is wrong, adapt the *simulator* (turn on `δ`,
  calibrate noise, or train on WK3) — see the discrepancy discussion. Population
  adaptation sharpens within the simulator's world; it cannot rescue a wrong one.

---

## 8. Recommendation

The **`ψ`-conditioned network** is the design that genuinely delivers the stated
goal, because generalization (training spread over `ψ`) and adaptation
(conditioning input `ψ`) live in *different places* and never compete. The
mixture / transfer routes are good quicker wins when changing the network's
inputs isn't worth it. In all cases: NUTS owns the low-dimensional population
`ψ` (do-once, trusted); the amortized net owns the reusable per-subject
`θ_s | x_s, ψ`.
