# Amortized inference for many individuals: scaling and exactness

A design note written after the scaling test in
[`python/experiments/WK_hierarchical_scaling.ipynb`](../experiments/WK_hierarchical_scaling.ipynb).
It reviews [AMORTIZATION_POPULATION.md](AMORTIZATION_POPULATION.md) for the case where the number of
individuals N grows, and proposes two additions to it:

- a correction with the exact likelihood (§4);
- a two-stage fit of the population parameters (§5).

It builds on:

- [AMORTIZATION.md](AMORTIZATION.md): the single-subject network;
- [AMORTIZATION_POPULATION.md](AMORTIZATION_POPULATION.md): the ψ-conditioned network;
- [CONJUGACY.md](CONJUGACY.md): the μ_wk2 hybrid.

---

## 1. Two problems

The hierarchical posterior factorizes as

```
p(ψ, θ_1:N | x_1:N)  =  p(ψ | x_1:N) · Π_m p(θ_m | x_m, ψ)
```

- ψ: the population parameters.
- θ_m: one individual's parameters (R, C, ρ, α, μ_wk2, σ and the δ hyperparameters, about 8–10
  numbers).
- x_m: that individual's data (52 numbers at fixed times).

"Many individuals" covers two problems:

- **(A) Fitting a large population once.** NUTS on the joint model, whose cost grows with N.
- **(B) New individuals arriving**, as in a digital twin in use. Each needs its posterior quickly,
  given what the population has taught.

Amortization clearly pays for (B): one trained network, then one forward pass per individual. For
(A), it helps only if ψ is also estimated without a full NUTS fit.

## 2. What the scaling test shows

The paper's settings for the hierarchical models: 3 chains of 500 warm-up and 500 sampling
iterations, adapt_delta = 0.95, init radius 0.5.

| N | model | wall time | time per gradient | gradients per iteration | divergences | max R-hat | min ESS per minute |
|---|---|---|---|---|---|---|---|
| 9 | common δ | 2.5 min | 1.5 ms | 33 | 0 | 1.008 | 95 |
| 9 | shared δ | 2.3 min | 1.5 ms | 46 | 0 | 1.014 | 133 |
| 25 | common δ | 5.8 min | 4.0 ms | 32 | 0 | 1.014 | 32 |
| 25 | shared δ | 6.6 min | 4.3 ms | 43 | 0 | 1.026 | 15 |
| 50 | common δ | 18.8 min | 8.7 ms | 42 | 0 | 1.023 | 12 |
| 50 | shared δ | 18.6 min | 9.3 ms | 40 | 0 | 1.015 | 6 |

- **The cost grows about linearly.** The time per gradient grows as N^1.03–1.05, while the number of
  gradients per iteration stays flat. Wall time grows as N^1.16–1.21, which extrapolates, roughly, to
  4–5 hours at N = 500.
- **Warm-up takes about 80% of the time** at every size.
- **Effective samples per minute fall faster than the cost grows,** by a factor of 8–20 between N = 9
  and N = 50.
- **Starting values matter.** With Stan's default init radius of 2, one of the three common-δ chains
  at N = 50 was still at warm-up iteration 80 after 28 minutes, while the other two finished warm-up
  in 12 minutes.

So at N = 50, NUTS is slower but feasible. The baseline an amortized method has to beat is cheap
engineering:

- `reduce_sum` over individuals, so the likelihood's sum runs in parallel on many cores;
- good starting values (a small init radius, or starting from the individual fits);
- reusing the adapted step size and metric between fits.

## 3. Where AMORTIZATION_POPULATION.md falls short

The design is right for (B): the ψ-conditioned network gives a new individual's posterior given a
fitted population. Two things remain open:

- **Cost as N grows.** NUTS still supplies ψ. That needs the full hierarchical fit over all N
  individuals, which is the cost that grows. The design solves (B), not (A).
- **Exactness.** A neural posterior is an approximation, whose accuracy SBC and comparisons with
  NUTS can check but not guarantee.
  - Calibrated uncertainty is the paper's main claim.
  - The application data are where a network trained on simulations is least reliable. That is the
    misspecification theme of the paper itself.

## 4. Addition 1: correct with the exact likelihood

The PI-GP likelihood is Gaussian and cheap (n = 52), so the network does not have to be the final
answer. Use it as an importance-sampling proposal (Dax et al. 2023):

```
for each individual m:
    θ^(k) ~ q(θ | x_m),                                           k = 1..K
    log w^(k) = log p(x_m | θ^(k)) + log π(θ^(k)) − log q(θ^(k) | x_m)
    self-normalize w; check the effective sample size and Pareto k̂ (PSIS)
    if k̂ > 0.7: fall back to NUTS for this individual
```

Here π is the prior the draws should follow:

- the broad prior p₁ for stage 1 of §5;
- the hierarchical prior p(θ | ψ) for a new individual given a fitted population, using the
  ψ-conditioned network q(θ | x_m, ψ).

What this gives:

- **Exact draws.** The reweighted draws follow the exact posterior of the paper's model, up to Monte
  Carlo error; they are not an approximation of it.
- **A failure alarm.** k̂ flags individuals the network handles badly, including real data outside
  the training simulations. The fallback keeps every individual's posterior exact.
- **The evidence.** The mean of the unnormalized weights is an unbiased estimate of the evidence
  p(x_m | ·). That is useful for comparing models, e.g. common against shared δ.
- **The μ_wk2 hybrid still applies.** Weight with the likelihood marginalized over μ_wk2, then draw
  μ_wk2 from its Gaussian conditional (`recover_mu_wk2`). (Not used by `wk_amortized.py`, which puts
  μ_wk2 in the flow.)

## 5. Addition 2: take ψ out of NUTS with a two-stage fit

This is the scheme of Lunn et al. (2013).

- **Stage 1.** For every individual, draw from p₁(θ_m | x_m) ∝ p(x_m | θ_m) p₁(θ_m) under a broad
  prior p₁. A network trained on p₁ and corrected as in §4 produces exactly these, in any number.
- **Stage 2.** Gibbs sampling of the hierarchical model:

```
repeat:
    ψ ~ p(ψ | θ_1:N)                  # prior terms only: p(ψ) Π_m p(θ_m | ψ)
    for m in 1..N (in parallel):
        propose θ* from individual m's stage-1 draws
        accept with probability min(1, [p(θ* | ψ) / p₁(θ*)] / [p(θ_m | ψ) / p₁(θ_m)])
```

- **Stage 2 never evaluates a GP likelihood**, because the likelihood cancels from the acceptance
  ratio. An iteration costs a few prior-density evaluations per individual, so thousands of
  individuals are cheap.
- **Stage 1 is embarrassingly parallel.** Amortized, it is one forward pass per individual, so adding
  an individual costs a forward pass plus its share of stage 2.
- **To test: small τ.** When the population is tight, p(θ_m | ψ) is much narrower than p₁. Few
  stage-1 draws then fall where it matters, and acceptance drops. More stage-1 draws fix this, and
  they are cheap here; monitor the acceptance rate of every individual.
- **Fully amortized alternative.** Learn p(ψ | x_1:N) with a set network over individuals
  (Rodrigues et al. 2021; Habermann et al. 2025). It is the fastest option, but approximate, and
  §4's reweighting does not apply directly to ψ.

## 6. A requirement on the model

The cancellation in §5 needs individuals to share information only through the population prior
p(θ_m | ψ). Parameters shared inside every individual's likelihood break it:

| model | shared inside every individual's likelihood |
|---|---|
| common δ, simulation (`WK2_common_delta.stan`) | ρ_δ, α_δ, σ_P, σ_Q |
| common δ, real data (`WK2_common_delta_per.stan`) | ρ_δ, α_δ |
| shared δ, simulation (`WK2_shared_delta.stan`) | σ_P, σ_Q |
| shared δ, real data (`WK2_shared_delta_per.stan`) | none |

There are two options:

- **Make them per individual**, with a population prior: shared δ with a separate σ for each
  individual, as the real-data models already do for σ. This is the natural model to amortize.
- **Keep them shared**, condition the network on them, and update them in stage 2 using the
  likelihood. This loses most of the saving.

## 7. The options side by side

| approach | learned | exact likelihood used | exact | cost as N grows |
|---|---|---|---|---|
| NUTS (current) | nothing | in every gradient | yes | grows with N (§2) |
| AMORTIZATION_POPULATION.md | θ_m given ψ | in the NUTS fit for ψ | ψ yes, θ_m approximate | full fit still needed for ψ |
| §4 + §5 | θ_m under p₁ | importance weights | stage 1 yes, with the k̂ check; stage 2 only as the number of stage-1 draws grows | one forward pass per individual, then a cheap stage 2 |
| set network for ψ | θ_m and ψ | no | no | one forward pass |

All of them target the same factorization (§1). They differ in which factor is learned and in
where the exact likelihood comes in.

## 8. Validation plan

1. **Apply the prior fix first** (`PAPER_NOTES.md` 1.1: logit-scale non-centering, with τ free to
   go small). The amortized model should target the prior the paper will use.
2. **Model:** shared δ with a separate σ for each individual (§6).
3. **Training:** WK2 + δ simulations under p₁, i.e. the validation track of AMORTIZATION.md. Reuse
   `amortized/` (`AmortizedWK2Spec`, `train_npe`, `sbc`, `compare_to_nuts`). (The example wrote its
   own module, `wk_amortized.py`, on zuko instead.)
4. **Reference:** NUTS on the 50-individual population of the scaling notebook, rerun with the
   corrected prior.
5. **Measure:**
   - coverage and width of R and C, against NUTS and against the truth;
   - the distribution of k̂ and the share of fallbacks;
   - stage-2 acceptance rates;
   - wall time against N, and the N at which it breaks even with NUTS.
6. **Then the application track:** WK3 data and the real data, where k̂ is the misspecification
   alarm.

## 9. What the example showed

[`python/experiments/WK_amortized_two_stage.ipynb`](../experiments/WK_amortized_two_stage.ipynb)
implements §4–§6 on the WK2 model with discrepancy, running on one GPU. The code is in
[`python/experiments/wk_amortized.py`](../experiments/wk_amortized.py). Its p1 is the paper's
individual prior except for μ_wk2 ~ N(110, 30²) in place of the data-dependent N(mean(y_P), 20²),
which cannot be amortized as it stands; the NUTS references use the same p1.

- **Stage 1 (§4) works.** A neural spline flow was trained in 8 minutes on fresh simulations.
  - It needed data features from the two replicate cycles (means, half-differences, the log RMS of
    the differences) to learn the noise levels.
  - The WK3 data lie partly outside the flow's training distribution, so the flow alone gets ρ
    wrong.
  - The exact correction fixes this. Adaptive importance sampling (a Student-t fitted to the
    weighted draws, mixed with the flow) handles the individuals with k̂ > 0.7. The result matches
    NUTS on all nine parameters, for all 50 individuals in 20 s. (The NUTS fallback of §4 is applied
    only when one is supplied, and never in the focused rounds; no run so far has needed it.)
- **Stage 2 had to change.**
  - The Gibbs version of §5 mixes badly when τ is small; it is the centred parametrization.
  - The notebook instead samples ψ from its marginal posterior. The marginal likelihood of ψ is
    estimated from each individual's stage-1 draws (as Arruda et al. do), and each individual is
    then drawn by resampling its stage-1 draws.
  - The stage-1 prior is refocused around the population for a few rounds.
- **The small-τ risk of §5 is real, and the sampler was the larger part of it.** The corrected prior
  lets τ become small: at N = 50, τ_R ≈ 0.04 on the logit scale.
  - Each individual then rests on a few dozen effective stage-1 draws.
  - With stage 2 run to convergence (R-hat ≤ 1.01, ESS ≥ 400), the population parameters and the
    individuals agree with NUTS: individual medians within 0.05 NUTS standard deviations at N = 15
    (largest 0.14) and 0.04–0.06 at N = 50 (largest 0.28), widths within 10%. The earlier fixed-length
    run had individuals off by up to 0.8 sd at N = 50; that was the sampler.
  - Stage 2 remains consistent only as the number of stage-1 draws grows; `ess_per_individual` is the
    diagnostic.
- **Cost:**

  | | N = 15 | N = 50 | N = 500 |
  |---|---|---|---|
  | amortized (after 8 min of training; stage 2 run to convergence) | 6.3 min | 12.9 min | 15.7 min |
  | of which stage 1 | 6 s | 20 s | 214 s |
  | NUTS, same model | 20 min | 105 min | not run |

- **Coverage of the physical values falls as N grows** once the population prior can learn a small
  spread. NUTS and the amortized fit agree on this. With NUTS the 95% intervals contain the true R and
  C for 87% of individuals at N = 15 and for 50% and 30% at N = 50; the amortized fits give 93%, 48% and
  26% for R and 87%, 32% and 16% for C at N = 15, 50 and 500 (this run; the coverage notebook gave 24%
  and 19% at N = 500, and runs differ by up to 0.12). See `PAPER_NOTES.md`, 1.1.
- **Where the model is right, the intervals have their nominal coverage or more**
  ([`WK_amortized_coverage.ipynb`](../experiments/WK_amortized_coverage.ipynb), part A). On data from
  the hierarchical model, 95% coverage is 0.91–0.97 with τ = 0.19. With τ = 0.05 it is 0.98–1.00,
  consistent with stage 2 overestimating a small τ. This is coverage at two fixed values of ψ (8
  replicates at N = 50, one data set at N = 500), not simulation-based calibration over the
  hyperprior, so "calibrated" is not the right word for it.
- **Why τ collapses on WK3: the likelihood, not the prior.** With no prior on τ at all, the marginal
  likelihood of τ_R from the stage-1 draws (only R pooled, μ profiled out) falls monotonically from
  τ ≈ 0 on the 50 WK3 individuals, by 5 log-units at the true spread of 0.19, and the penalty is a sum
  over individuals; on 50 individuals simulated from the model it is flat. The individual WK2+δ
  posteriors on WK3 data have accurate centres (rank correlation 0.76 with the physical R, spread
  0.17 against 0.14) but a posterior sd of 0.67: the population model sees centres that agree far
  more than their stated uncertainties allow, and concludes τ = 0. Conservative individual intervals
  plus pooling collapse the spread. A floor on τ from prior knowledge prevents it, and the data can
  only widen it; the floor has to be hard, since a soft lognormal prior was overwhelmed at N = 500.
  (Session scratchpad `tau_likelihood.py`; to be moved into the coverage notebook.)
- **Stage 2 now runs until it converges, and that exposed a weakness.** The chains are extended in blocks
  until the rank-normalized R-hat of every population parameter is below 1.01 and its bulk and tail ESS are
  at least 400. Fits that fail at the cap are marked.
  - In the coverage notebook, 25 of 50 fits needed longer chains, and 9 did not converge within 125,000
    iterations (worst R-hat 1.55).
  - Most likely these are the fits with a very small population spread. There the stage-1 draws estimate
    the marginal likelihood poorly, and the random walk mixes badly.
  - The fixed-length version returned such fits without a warning.
  - **HMC was tried and is not better** (`stage2_collapsed(sampler="hmc")`, compared with the random
    walk on the same 12 saved sets of final stage-1 draws: 8 tight and 2 moderate replicates at N = 50,
    the τ = 0.05 fixed fit at N = 50, and the unlucky-anchor cut at N = 500). The two samplers give the
    same posteriors everywhere (median shifts 0.00–0.06 posterior sd, largest 0.11). Under the rule
    (R-hat ≤ 1.01, ESS ≥ 400) the random walk converged in 10 of 12 and HMC in 9 of 12; the failures are
    marginal (tail ESS 156–333, or R-hat 1.01–1.02), fall on different sets for the two samplers, and all
    sit in the heavy lower tail of log τ. HMC needs 4–25× fewer iterations, but each costs 10 gradient
    evaluations, so on the GPU its wall time equals the random walk's at N = 50 and is 3× longer at
    N = 500 with the cut's 32 chains (39 min against about 12). It also has divergent transitions
    (0.02–0.3%); longer trajectories (20 leapfrog steps, target acceptance 0.9–0.95) remove them and
    converge on the replicate that failed, at 2–4× the time. The random walk stays the default. The residual failures all involve the τ → 0 tail,
    which a floor on τ from prior knowledge removes.
  - Between reruns, coverage at N = 50 varies by up to 0.12, because GPU non-determinism is amplified by the
    Monte Carlo stages.
- **The population spread can come from anchors.** A few individuals with measured values give a posterior
  for τ, and stage 2 takes it as given instead of learning it from the misspecified likelihood (a cut).
  The anchors' mean gives the bias of the centre. With 5–10 anchors at N = 50, coverage averages
  0.94–0.97. It fails when the anchors happen to be similar. With the cut, stage 2 runs 32 chains
  (4 per τ value), so a fit at N = 500 takes about 35 minutes instead of about 20. Stage 1 is the same for
  every anchor set and could be shared between them.
- **Flow matching is not a better stage-1 estimator here**
  ([`WK_flow_matching.ipynb`](../experiments/WK_flow_matching.ipynb)). It trains 2.6× faster but fits slightly
  worse (0.08 nats), is a worse proposal on the WK3 data (48% of individuals need adaptation, against none for
  the spline flow), and its densities cost 14–100× the spline flow's, so stage 1 is about 20× slower per
  individual. A Student-t kernel mixture on its draws removes the density cost but is a poorer proposal still.
  After adaptation all four arms give the same posteriors.
- **The under-coverage on WK3 comes from the model, not from the inference.**
  - Under misspecification, τ is learned too small, and the centre of C carries the low-fidelity bias.
  - Holding τ at a realistic spread (0.2) and correcting the centre with 3–10 anchor individuals
    restores 95% coverage to 0.97–1.00 at N = 50 and 500. The intervals are about 4× narrower than
    without pooling.
  - Neither step works alone. The table is in `PAPER_NOTES.md`, 1.1.

## 10. Related work

- **Arruda et al., ICML 2024.** Amortized per-individual posteriors for nonlinear mixed-effects
  models, followed by population inference. This is the closest work; position the paper against it.
  [proceedings](https://proceedings.mlr.press/v235/arruda24a.html)
- **Rodrigues et al., NeurIPS 2021 (HNPE).** Neural posterior estimation with global parameters
  shared across observations. [arXiv:2102.06477](https://arxiv.org/abs/2102.06477)
- **Habermann et al., Bayesian Analysis 2025.** Amortized Bayesian multilevel models.
  [arXiv:2408.13230](https://arxiv.org/abs/2408.13230)
- **Dax et al., Phys. Rev. Lett. 130, 171403 (2023).** Neural importance sampling, i.e. §4.
  [PRL](https://link.aps.org/pdf/10.1103/PhysRevLett.130.171403)
- **Lunn et al., JRSS C 62(4), 551–572 (2013).** The two-stage scheme of §5.
  [JRSS C](https://academic.oup.com/jrsssc/article-abstract/62/4/551/7081465)
