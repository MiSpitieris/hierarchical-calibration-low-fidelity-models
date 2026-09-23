"""Bounded NPE vs FMPE readout: small shared set, tight budgets, one NUTS ref.

FMPE is deliberately given a smaller/faster net since its per-epoch cost on CPU
is ~1-2 orders of magnitude above NPE. Goal: a quick apples-to-apples posterior
readout, not a fully-tuned estimator.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "python")

from wk2_pymc_claude.amortized import AmortizedWK2Spec, simulate_one
from wk2_pymc_claude.amortized.evaluate import nuts_reference, sbc
from wk2_pymc_claude.amortized.npe import simulate_dataset, train_npe

spec = AmortizedWK2Spec(kind="nodelta")
print("[0] shared 8k dataset ...", flush=True)
t = time.time()
data = simulate_dataset(spec, 8000, seed=0)
print(f"    {time.time()-t:.1f}s", flush=True)

true = {"R": 1.2, "C": 1.0, "rho": 0.30, "alpha": 18.0, "sigmaP": 4.0, "sigmaI": 10.0}
row = np.array([true[n] for n in spec.param_names])
y = simulate_one(spec, row, np.random.default_rng(7), mu_wk2=90.0)

print("[0] NUTS reference ...", flush=True)
t = time.time()
idata = nuts_reference(spec, y, draws=600, tune=600, chains=2, target_accept=0.9, seed=0)
import arviz as az  # noqa: E402

names = list(spec.param_names) + ["mu_wk2"]
nuts_vals = {n: idata.posterior[n].values.reshape(-1) for n in names}
print(f"    NUTS {time.time()-t:.1f}s  max r_hat={az.summary(idata)['r_hat'].max():.3f}", flush=True)

CONFIGS = {
    "npe": dict(method="npe", max_num_epochs=60, stop_after_epochs=10,
                embedding_dim=20, embedding_hidden=80, embedding_layers=4, hidden_features=64),
    "fmpe": dict(method="fmpe", max_num_epochs=20, stop_after_epochs=5,
                 embedding_dim=12, embedding_hidden=40, embedding_layers=2, hidden_features=32),
}

res = {}
for m, cfg in CONFIGS.items():
    print(f"[*] training {m} (bounded) ...", flush=True)
    t = time.time()
    est = train_npe(spec, dataset=data, seed=0, training_batch_size=512, show_progress=False, **cfg)
    ttrain = time.time() - t
    t = time.time()
    est.sample(y, n=1000, seed=1)
    tsamp = (time.time() - t) * 1000
    print(f"    {m}: train={ttrain:.1f}s  sample(1000)={tsamp:.0f}ms", flush=True)
    _, pvals = sbc(est, spec, n_trials=120, n_posterior=200, seed=11)
    post = est.sample_with_mu(y, n=2000, seed=0)
    res[m] = {"pvals": pvals, "post": post, "ttrain": ttrain, "tsamp": tsamp}
    print(f"    {m}: SBC done", flush=True)

print("\n=== SBC KS p-values (large = calibrated) ===", flush=True)
print(f"{'param':8s} {'NPE':>8s} {'FMPE':>8s}")
for k, name in enumerate(spec.param_names):
    print(f"{name:8s} {res['npe']['pvals'][k]:8.3f} {res['fmpe']['pvals'][k]:8.3f}")

print("\n=== Marginals mean+/-sd (truth | NUTS | NPE | FMPE) ===", flush=True)
print(f"{'param':8s} {'truth':>7s} {'NUTS':>14s} {'NPE':>14s} {'FMPE':>14s}")
for name in names:
    tv = true.get(name, 90.0 if name == "mu_wk2" else float("nan"))
    nv = nuts_vals[name]
    pv = np.asarray(res["npe"]["post"][name])
    fv = np.asarray(res["fmpe"]["post"][name])
    print(f"{name:8s} {tv:7.2f} {nv.mean():6.2f}+-{nv.std():5.2f} "
          f"{pv.mean():6.2f}+-{pv.std():5.2f} {fv.mean():6.2f}+-{fv.std():5.2f}")
print(f"\ntrain: NPE={res['npe']['ttrain']:.0f}s  FMPE={res['fmpe']['ttrain']:.0f}s  "
      f"| sample(1000): NPE={res['npe']['tsamp']:.0f}ms  FMPE={res['fmpe']['tsamp']:.0f}ms", flush=True)
print("QUICK COMPARISON DONE", flush=True)
