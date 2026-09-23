"""Head-to-head: NPE (normalizing flow) vs FMPE (flow matching).

Same shared training set, same embedding, same SBC + vs-NUTS protocol, one NUTS
reference for both. Run from the python/ dir:  python -m wk2_pymc_claude.amortized._compare_npe_fmpe
"""

import sys
import time

import numpy as np

sys.path.insert(0, "python")

from wk2_pymc_claude.amortized import AmortizedWK2Spec, simulate_one  # noqa: E402
from wk2_pymc_claude.amortized.evaluate import nuts_reference, sbc  # noqa: E402
from wk2_pymc_claude.amortized.npe import simulate_dataset, train_npe  # noqa: E402

N_SIMS = 20000
SBC_TRIALS = 150
SBC_DRAWS = 200
MAX_EPOCHS = 80
STOP_AFTER = 12

spec = AmortizedWK2Spec(kind="nodelta")

print(f"[0] shared {N_SIMS//1000}k dataset ...", flush=True)
t = time.time()
data = simulate_dataset(spec, N_SIMS, seed=0)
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


def run(method):
    t = time.time()
    est = train_npe(spec, method=method, dataset=data, seed=0, max_num_epochs=MAX_EPOCHS,
                    stop_after_epochs=STOP_AFTER, training_batch_size=512, show_progress=False)
    ttrain = time.time() - t
    t = time.time()
    est.sample(y, n=1000, seed=1)
    tsamp = (time.time() - t) * 1000
    _, pvals = sbc(est, spec, n_trials=SBC_TRIALS, n_posterior=SBC_DRAWS, seed=11)
    post = est.sample_with_mu(y, n=2000, seed=0)
    print(f"    {method}: train={ttrain:.1f}s  sample(1000)={tsamp:.0f}ms", flush=True)
    return {"pvals": pvals, "post": post}


res = {}
for m in ("npe", "fmpe"):
    print(f"[*] {m} ...", flush=True)
    res[m] = run(m)

print("\n=== SBC KS p-values (large = calibrated) ===", flush=True)
print(f"{'param':8s} {'NPE':>8s} {'FMPE':>8s}")
for k, name in enumerate(spec.param_names):
    print(f"{name:8s} {res['npe']['pvals'][k]:8.3f} {res['fmpe']['pvals'][k]:8.3f}")

print("\n=== Marginals: mean +/- sd (truth | NUTS | NPE | FMPE) ===", flush=True)
print(f"{'param':8s} {'truth':>7s} {'NUTS':>15s} {'NPE':>15s} {'FMPE':>15s}")
for name in names:
    tv = true.get(name, 90.0 if name == "mu_wk2" else float("nan"))
    nv = nuts_vals[name]
    pv = np.asarray(res["npe"]["post"][name])
    fv = np.asarray(res["fmpe"]["post"][name])
    print(f"{name:8s} {tv:7.2f} {nv.mean():7.2f}+-{nv.std():5.2f} "
          f"{pv.mean():7.2f}+-{pv.std():5.2f} {fv.mean():7.2f}+-{fv.std():5.2f}")
print("COMPARISON DONE", flush=True)
