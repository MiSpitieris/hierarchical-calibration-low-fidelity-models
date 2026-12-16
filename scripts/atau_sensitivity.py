"""Appendix SM8: sensitivity of the pooling results to the lower bound a_tau of the population spreads,
tau ~ U(a_tau, 2).

The paper uses a_tau = 1 for R, C (Windkessel) and u (toy), and tau stays on that bound in every fit. This script
refits with a_tau in A_TAUS (1 is the control, which must reproduce the paper) and stores the results in
``results/sensitivity/``:

* ``--part case``: the three case studies with NUTS (toy, Windkessel simulation, real data), both hierarchical
  models, against the individual model with delta as in Table 3. The Stan models are copies of the models in
  ``stan/`` with ``real<lower=1, upper=2> tau...`` replaced by ``real<lower=a_tau, upper=2>`` and ``a_tau`` added to
  the data; the copies live in the git-ignored ``.stan_build/sensitivity``. Sampler settings and seeds are the
  notebooks'.
* ``--part stage1`` and ``--part stage2``: the population-size study of Section 7 (M = 15, 50, 500) with the
  amortized scheme. ``stage1`` repeats the reference run (seed 0, the notebook's rounds and fallback) and saves its
  final stage-1 draws; ``stage2`` reruns stage 2 on them for every a_tau, on all and on half of the draws (the check
  for the finite-S bias: R and C are not focused, so a small a_tau leaves few effective draws).
* ``--part tables``: markdown tables of everything, in ``results/sensitivity/atau_tables.md``.

Nothing in the repository's models or notebooks is changed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import pickle
import re
import time
from pathlib import Path

import numpy as np

from hiercal import paths

RESULTS = paths.RESULTS / "sensitivity"
BUILD = paths.BUILD / "sensitivity"
A_TAUS = (0.1, 0.25, 0.5, 1.0)
B_TAU = 2.0
QS = np.array([0.025, 0.25, 0.5, 0.75, 0.975])

# model -> (path under stan/, number of tau bounds to patch)
PATCHED = {
    "toy_common": ("toy/toy_common_delta.stan", 1),
    "toy_shared": ("toy/toy_shared_delta.stan", 1),
    "wk_common": ("wk2/WK2_common_delta.stan", 2),
    "wk_shared": ("wk2/WK2_shared_delta.stan", 2),
    "real_common": ("wk2_periodic/WK2_common_delta_per.stan", 2),
    "real_shared": ("wk2_periodic/WK2_shared_delta_per.stan", 2),
}


# --------------------------------------------------------------------------- Stan models

def patched_stan_file(key: str) -> Path:
    """The model of ``key`` with tau ~ U(a_tau, 2) and a_tau as data (written only when it changes)."""

    rel, expected = PATCHED[key]
    source = (paths.STAN / rel).read_text()
    text, n = re.subn(r"real<lower=1, upper=2> (tau\w*);", r"real<lower=a_tau, upper=2> \1;", source)
    if n != expected:
        raise RuntimeError(f"{rel}: patched {n} tau bounds, expected {expected}")
    text, k = re.subn(r"^data \{\n", "data {\n  real<lower=0, upper=2> a_tau; // lower bound of the population "
                      "spreads (a_tau sensitivity)\n", text, count=1, flags=re.M)
    if k != 1:
        raise RuntimeError(f"{rel}: no data block")
    target = BUILD / Path(rel).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_text() != text:
        target.write_text(text)
    return target


def compile_all():
    import cmdstanpy
    from hiercal import stan_runner as sr

    sr.setup_cmdstan()
    for key in PATCHED:
        cmdstanpy.CmdStanModel(stan_file=str(patched_stan_file(key)))
    for rel in ["stan/toy/toy_delta.stan", "stan/wk2_periodic/WK2_delta_per.stan"]:
        sr.load_model(rel)


def _diagnose(fit) -> dict:
    """Divergences, tree-depth hits, rank-normalized R-hat and bulk/tail ESS over every sampled quantity."""

    from arviz_stats.base import array_stats

    raw = fit.draws(concat_chains=False)                                                  # (draws, chains, columns)
    cols = [k for k, c in enumerate(fit.column_names) if not c.endswith("__")]
    x = np.transpose(raw[:, :, cols], (1, 0, 2)).astype(float)
    sd = x.reshape(-1, x.shape[2]).std(0)
    x = x[:, :, sd > 0]                                                                   # constants have no R-hat
    rhat = np.nan_to_num(array_stats.rhat(x, chain_axis=0, draw_axis=1), nan=np.inf)
    bulk = array_stats.ess(x, chain_axis=0, draw_axis=1, method="bulk")
    tail = array_stats.ess(x, chain_axis=0, draw_axis=1, method="tail", prob=(0.05, 0.95))
    names = [fit.column_names[k] for k, keep in zip(cols, sd > 0) if keep]
    return dict(divergences=int(np.sum(fit.divergences)), max_rhat=float(rhat.max()),
                worst=names[int(np.argmax(rhat))], min_ess_bulk=float(np.nanmin(bulk)),
                min_ess_tail=float(np.nanmin(tail)))


def run_fit(job: dict) -> dict:
    """One NUTS fit (in a worker process). Returns the draws of ``keep`` and the diagnostics."""

    import cmdstanpy
    from hiercal import stan_runner as sr

    sr.setup_cmdstan()
    if job["model"] in PATCHED:
        model = cmdstanpy.CmdStanModel(stan_file=str(patched_stan_file(job["model"])))
    else:
        model = sr.load_model(job["model"])
    data = sr._as_stan_data(job["data"])
    if job.get("a_tau") is not None:
        data["a_tau"] = float(job["a_tau"])
    control = dict(job.get("control", {}))
    start = time.time()
    fit = model.sample(data=data, chains=3, parallel_chains=3, iter_warmup=job["warmup"],
                       iter_sampling=job["iter"] - job["warmup"], seed=job["seed"],
                       adapt_delta=control.get("adapt_delta"), max_treedepth=control.get("max_treedepth"),
                       show_progress=False)
    out = {name: fit.stan_variable(name).astype(np.float64) for name in job["keep"]}
    return dict(label=job["label"], draws=out, diag=_diagnose(fit) | dict(seconds=time.time() - start),
                control=control)


# --------------------------------------------------------------------------- case studies: data

def toy_data():
    """``toy_paper_code.ipynb``, cell 5."""
    from hiercal.rcompat import RRandom, seq_by

    X_loc = np.array([0.11, 0.4322222, 0.7544444, 1.076667, 1.398889, 1.721111, 2.043333, 2.365556, 2.687778,
                      3.01])
    u_val = seq_by(0.8, 1.7, 0.1)
    rng = RRandom()
    rng.set_seed(123)
    offsets = rng.runif(len(u_val), 0.5, 5)
    xobs = np.tile(X_loc, 3)
    N = len(xobs)
    rng.set_seed(0)
    dev = rng.runif(len(u_val), 0.1, 0.25)
    X_mat = xobs + dev[:, None]
    y = np.empty((len(u_val), N))
    dl = []
    for i in range(len(u_val)):
        rng.set_seed(0)
        y[i] = 3.5 * np.exp(-u_val[i] * xobs) + offsets[i] + rng.rnorm(N, 0, 0.3)
        dl.append(dict(x=X_mat[i], y=y[i], N=N, x_pred=X_mat[i], N_pred=N))
    ids = np.arange(1, len(u_val) + 1)
    return dict(population=dict(x=X_mat, y=y, N=N, Ns=len(ids), id=ids), individual=dl, truth={"u": u_val})


def wk_sim_data():
    """``WK_simulation_study.ipynb``, cell 5, checked against the data saved with its fits."""
    from hiercal.rcompat import RRandom, read_rds, round_index, seq_by
    from hiercal.windkessel import fit_wk2_pressure, wk3_simulate

    d = read_rds(paths.DATA / "Inflow_time.rds")
    R_val, C_val = [1, 1.15, 1.3], [1.1, 0.95, 1.25]
    Rtrue, Ctrue = np.tile(R_val, len(C_val)), np.repeat(C_val, len(R_val))
    Ns = len(Rtrue)
    flow, time_ = d["inflow"].to_numpy() * 0.95, d["time"].to_numpy()
    nP, nI, nc, nflow = 12, 14, 2, len(flow)
    rng = RRandom()
    rng.set_seed(123)
    Zvec = rng.sample(seq_by(0.02, 0.1, 0.01), Ns, replace=True)
    yP, tP = np.empty((Ns, nP * nc)), np.empty((Ns, nP * nc))
    yI, tI = np.empty((Ns, nI * nc)), np.empty((Ns, nI * nc))
    for i in range(Ns):
        Psim = wk3_simulate(flow, time_, R=Rtrue[i], C=Ctrue[i], Z=Zvec[i])
        indP, indI = round_index(nflow, nP), round_index(nflow, nI)
        rng.set_seed(123)
        Pnoise, Inoise = rng.rnorm(nP * nc, 0, 4), rng.rnorm(nI * nc, 0, 10)
        yP[i] = np.tile(Psim[indP], nc) + Pnoise
        yI[i] = np.tile(flow[indI], nc) + Inoise
        tP[i], tI[i] = np.tile(time_[indP], nc), np.tile(time_[indI], nc)
    saved = pickle.load(open(paths.RESULTS / "case_studies" / "post_wk2_sim.pkl", "rb"))
    assert np.abs(yP - saved["data"]["yP"]).max() < 1e-8 and np.abs(yI - saved["data"]["yI"]).max() < 1e-8
    ids = np.arange(1, Ns + 1)
    baseline = {p: np.column_stack([df[p].to_numpy() for df in saved["l_df_nwd"]]) for p in ["R", "C"]}
    # theta*: the WK2 fit to the noise-free WK3 pressure, the best values the low-fidelity model can reach
    star = np.array([fit_wk2_pressure(flow, time_, saved["P_true"][:, i]) for i in range(Ns)])
    return dict(population=dict(nP=nc * nP, nI=nc * nI, tP=tP, tI=tI, yP=yP, yI=yI, id=ids, Ns=Ns),
                truth={"R": Rtrue + Zvec, "C": Ctrue}, star={"R": star[:, 0], "C": star[:, 1]}, baseline=baseline)


def real_data():
    """``data/data_trial.rds``; the baseline is the paper's individual model with delta (``data/post_wk2_trial.rds``),
    as in Table 3. Its C posteriors are wide and change by up to 25% between runs, so a refit would move the
    reductions by Monte Carlo error alone."""
    from hiercal.rcompat import read_rds

    data = read_rds(paths.DATA / "data_trial.rds")
    saved = read_rds(paths.DATA / "post_wk2_trial.rds")
    baseline = {p: np.column_stack([df[p].to_numpy() for df in saved["l_df_nwd"]]) for p in ["R", "C"]}
    return dict(population=data, truth=None, baseline=baseline)


# sampler settings of the notebooks
SETTINGS = {
    "toy_common": dict(iter=2000, warmup=1000, seed=123, control={}),
    "toy_shared": dict(iter=2000, warmup=1000, seed=123, control={}),
    "wk_common": dict(iter=1000, warmup=500, seed=123, control=dict(adapt_delta=0.95, max_treedepth=12)),
    "wk_shared": dict(iter=1000, warmup=500, seed=123, control=dict(adapt_delta=0.95, max_treedepth=12)),
    "real_common": dict(iter=1000, warmup=500, seed=0, control={}),
    "real_shared": dict(iter=1000, warmup=500, seed=0, control={}),
}
STUDY = {"toy": ("toy_common", "toy_shared"), "wk": ("wk_common", "wk_shared"),
         "real": ("real_common", "real_shared")}


def keep_vars(key):
    return ["u", "mu", "tau"] if key.startswith("toy") else ["R", "C", "mu_R", "tau_R", "mu_C", "tau_C"]


def case_studies(workers: int = 14):
    compile_all()
    data = {"toy": toy_data(), "wk": wk_sim_data(), "real": real_data()}
    jobs = []
    for study, keys in STUDY.items():
        for key in keys:
            for a in A_TAUS:
                jobs.append(dict(label=(study, key, a, "first"), model=key, data=data[study]["population"],
                                 a_tau=a, keep=keep_vars(key), **SETTINGS[key]))
    for i, d in enumerate(data["toy"]["individual"]):                                    # individual model with delta
        jobs.append(dict(label=("toy", "baseline", i, ""), model="stan/toy/toy_delta.stan", data=d,
                         a_tau=None, keep=["u"], iter=2000, warmup=1000, seed=123))
    ctx = multiprocessing.get_context("spawn")
    out = {}
    start = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(run_fit, j) for j in jobs]
        for f in concurrent.futures.as_completed(futures):
            r = f.result()
            out[r["label"]] = r
            print(f"{time.time() - start:6.0f} s  {r['label']}  div {r['diag']['divergences']}  "
                  f"R-hat {r['diag']['max_rhat']:.3f}", flush=True)
        # refit hierarchical fits with divergences once at adapt_delta 0.99
        retry = [dict(j, label=j["label"][:3] + ("refit",),
                      control=dict(j["control"], adapt_delta=0.99, max_treedepth=12))
                 for j in jobs if j["label"][3] == "first" and out[j["label"]]["diag"]["divergences"] > 0]
        for f in concurrent.futures.as_completed([pool.submit(run_fit, j) for j in retry]):
            r = f.result()
            out[r["label"]] = r
            print(f"{time.time() - start:6.0f} s  {r['label']}  div {r['diag']['divergences']}  "
                  f"R-hat {r['diag']['max_rhat']:.3f}", flush=True)
    baseline = {"wk": data["wk"]["baseline"], "real": data["real"]["baseline"]}
    n = len(data["toy"]["individual"])
    baseline["toy"] = {"u": np.column_stack([out[("toy", "baseline", i, "")]["draws"]["u"] for i in range(n)])}
    fits = {k: v for k, v in out.items() if k[1] != "baseline"}
    result = dict(fits=fits, baseline=baseline, truth={s: data[s]["truth"] for s in data}, star=data["wk"]["star"],
                  a_taus=A_TAUS,
                  minutes=(time.time() - start) / 60)
    with open(RESULTS / "atau_case.pkl", "wb") as fh:
        pickle.dump(result, fh)
    print(f"case studies: {(time.time() - start) / 60:.1f} min")


# --------------------------------------------------------------------------- Section 6: amortized

FLOW = paths.RESULTS / "amortized" / "flow_wk2_delta_range6.pt"
FIT = {15: dict(rounds=3), 50: dict(rounds=4), 500: dict(rounds=2, n_focused=20_000)}


def wk3_populations():
    """``WK_amortized_paper_prior.ipynb``: 50 individuals with seed 2026 (15 = the first 15) and 500 with 2027."""
    from hiercal.rcompat import read_rds, round_index
    from hiercal.windkessel import fit_wk2_pressure, wk3_simulate

    d = read_rds(paths.DATA / "Inflow_time.rds")
    flow, time_grid = d["inflow"].to_numpy() * 0.95, d["time"].to_numpy()
    indP, indI = round_index(len(time_grid), 12), round_index(len(time_grid), 14)

    def population(n, seed):
        rng = np.random.default_rng(seed)
        R2, C, R1 = rng.uniform(1, 1.3, n), rng.uniform(0.95, 1.25, n), rng.uniform(0.02, 0.1, n)
        yP, yI, star = np.empty((n, 24)), np.empty((n, 28)), np.empty((n, 2))
        for i in range(n):
            P = wk3_simulate(flow, time_grid, R=R2[i], C=C[i], Z=R1[i])
            star[i] = fit_wk2_pressure(flow, time_grid, P)
            yP[i] = np.tile(P[indP], 2) + rng.normal(0, 4, 24)
            yI[i] = np.tile(flow[indI], 2) + rng.normal(0, 10, 28)
        return dict(Y=np.concatenate([yP, yI], 1), phys=np.column_stack([R1 + R2, C]), star=star)

    pop50, pop500 = population(50, 2026), population(500, 2027)
    assert np.allclose(pop50["star"].mean(0).round(3), [1.209, 1.001])
    assert np.allclose(pop500["star"].mean(0).round(3), [1.207, 0.993])
    tP, tI = np.tile(time_grid[indP], 2), np.tile(time_grid[indI], 2)
    return {15: {k: v[:15] for k, v in pop50.items()}, 50: pop50, 500: pop500}, tP, tI


def stage1_job(spec: dict) -> dict:
    """The reference run of one size (seed 0) on one GPU; saves the final stage-1 draws and their focused prior."""
    from hiercal import stan_runner as sr
    import torch
    from hiercal import amortized as wa

    sr.setup_cmdstan()
    device, n = spec["device"], spec["n"]
    est = wa.load_estimator(FLOW, device)
    tP_np, tI_np, Yn = spec["tP"], spec["tI"], spec["Y"]
    tP, tI = torch.as_tensor(tP_np, device=device), torch.as_tensor(tI_np, device=device)
    individual_model = wa.stan_model("wk2_individual_p1_range")

    def fallback(i):
        fit = individual_model.sample(data=dict(nP=24, nI=28, tP=tP_np, tI=tI_np, yP=Yn[i, :24], yI=Yn[i, 24:],
                                                 phys_lo=wa.PHYS_RANGE[0], phys_hi=wa.PHYS_RANGE[1]),
                                      chains=4, iter_warmup=1000, iter_sampling=1250, seed=11, inits=0.5,
                                      show_progress=False)
        return wa.to_z(torch.as_tensor(np.column_stack([fit.stan_variable(p) for p in wa.PARAMS]))).numpy()

    lines = []
    post = wa.fit_population(est, torch.as_tensor(Yn, device=device), tP, tI, population="paper", seed=0,
                             log=lines.append, fallback=fallback, keep_draws=True, **FIT[n])
    prior = post["prior"]
    np.savez(RESULTS / f"atau_draws_{n}.npz", draws=post["draws"].astype(np.float32), center=prior.center,
             scale=prior.scale, focused=np.array([]) if prior.focused is None else prior.focused)
    th = wa.to_theta(torch.as_tensor(post["z"])).numpy()
    return dict(n=n, log=lines, minutes=post["seconds"] / 60, psi=post["psi"], rhat=post["rhat"],
                q={p: np.quantile(th[:, :, wa.PARAMS.index(p)], QS, 0) for p in ["R", "C"]},
                ess=post["ess_per_individual"], converged=post["converged"])


def stage2_job(spec: dict) -> dict:
    """Stage 2 with tau ~ U(a_tau, 2) on the saved draws of one size, on all or half of them."""
    import torch
    from hiercal import amortized as wa

    device, n, a, half = spec["device"], spec["n"], spec["a_tau"], spec["half"]
    wa.set_phys_range(0.5, 6.0)
    saved = np.load(RESULTS / f"atau_draws_{n}.npz")
    draws = saved["draws"].astype(np.float64)
    if half:
        draws = draws[:, ::2]
    focused = saved["focused"] if saved["focused"].size else None
    prior = wa.FocusedPrior(saved["center"], saved["scale"], focused=focused)
    wa.RANGE_HYPER["tau"] = (a, B_TAU)
    start = time.time()
    r = wa.stage2_collapsed(draws, prior=prior, device=device, population="paper", seed=101)
    th = wa.to_theta(torch.as_tensor(r["z"])).numpy()
    sd = {p: th[:, :, wa.PARAMS.index(p)].std(0) for p in ["R", "C"]}
    rng = np.random.default_rng(0)
    idx = rng.choice(len(r["psi"]["mu_R"]), size=min(4000, len(r["psi"]["mu_R"])), replace=False)
    return dict(n=n, a_tau=a, half=half, psi={k: np.asarray(v)[idx] for k, v in r["psi"].items()},
                q={p: np.quantile(th[:, :, wa.PARAMS.index(p)], QS, 0) for p in ["R", "C"]}, sd=sd,
                ess=r["ess_per_individual"], rhat=r["rhat"], converged=r["converged"], iterations=r["iterations"],
                mass_above=r["support_mass_above"], minutes=(time.time() - start) / 60)


def _gpu_pool(fn, specs, devices):
    """Run ``fn`` on every spec, one process per GPU, longest first (``cost``)."""
    groups = {d: [] for d in devices}
    load = {d: 0.0 for d in devices}
    for s in sorted(specs, key=lambda s: -s["cost"]):
        d = min(devices, key=lambda dd: load[dd])
        groups[d].append(dict(s, device=d))
        load[d] += s["cost"]
    ctx = multiprocessing.get_context("spawn")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices), mp_context=ctx) as pool:
        futures = [pool.submit(_run_serial, fn, g) for g in groups.values() if g]
        for f in concurrent.futures.as_completed(futures):
            results += f.result()
    return results


def _run_serial(fn, specs):
    out = []
    for s in specs:
        r = fn(s)
        print(f"done {fn.__name__} {s.get('n')} {s.get('a_tau', '')} {'half' if s.get('half') else ''}", flush=True)
        out.append(r)
    return out


def section6_stage1(devices):
    pops, tP, tI = wk3_populations()
    from hiercal import stan_runner as sr
    from hiercal import amortized as wa

    sr.setup_cmdstan()
    wa.stan_model("wk2_individual_p1_range")                                               # compile once, here
    specs = [dict(n=n, Y=pops[n]["Y"], tP=tP, tI=tI, cost=n) for n in (15, 50, 500)]
    res = _gpu_pool(stage1_job, specs, devices)
    with open(RESULTS / "atau_section6_stage1.pkl", "wb") as fh:
        pickle.dump(dict(runs={r["n"]: r for r in res}, pops=pops), fh)


def section6_stage2(devices):
    cost = {15: 6.4, 50: 12.0, 500: 9.2}                                                   # minutes per stage 2
    specs = [dict(n=n, a_tau=a, half=h, cost=cost[n] * (2 if a < 1 else 1))
             for n in (15, 50, 500) for a in A_TAUS for h in (False, True)]
    res = _gpu_pool(stage2_job, specs, devices)
    with open(RESULTS / "atau_section6_stage2.pkl", "wb") as fh:
        pickle.dump({(r["n"], r["a_tau"], r["half"]): r for r in res}, fh)


# --------------------------------------------------------------------------- tables

def _q(x, qs=QS):
    return np.quantile(x, qs, axis=0)


def case_tables() -> list[str]:
    res = pickle.load(open(RESULTS / "atau_case.pkl", "rb"))
    lines = []
    for study, keys in STUDY.items():
        params = ["u"] if study == "toy" else ["R", "C"]
        truth = res["truth"][study]
        lines.append(f"\n### {study}\n")
        lines.append("| model | a_tau | fit | divergences | max R-hat | min ESS | "
                     + " | ".join(f"tau{'' if study == 'toy' else '_' + p} median [95%]" for p in params)
                     + " | " + " | ".join(f"P(tau{'' if study == 'toy' else '_' + p} < a+0.02)" for p in params)
                     + " | " + " | ".join(f"{p}: reduction mean [min, max]" for p in params)
                     + (" | " + " | ".join(f"{p}: coverage 50% / 95%" for p in params) if truth else "")
                     + (" | " + " | ".join(f"{p}: coverage vs theta* 50% / 95%" for p in params)
                        if study == "wk" else "")
                     + " | " + " | ".join(f"{p}: median shift vs a=1 (sd), median / max" for p in params) + " |")
        ncol = lines[-1].count("|") - 1
        lines.append("|" + "---|" * ncol)
        base_w = {p: np.diff(_q(res["baseline"][study][p], [0.025, 0.975]), axis=0)[0] for p in params}
        for key in keys:
            for a in A_TAUS:
                fit = res["fits"].get((study, key, a, "refit")) or res["fits"][(study, key, a, "first")]
                which = "refit 0.99" if (study, key, a, "refit") in res["fits"] else "first"
                ref = (res["fits"].get((study, key, 1.0, "refit")) or res["fits"][(study, key, 1.0, "first")])["draws"]
                dr, dg = fit["draws"], fit["diag"]
                cells = [key.split("_")[1], f"{a:g}", which, str(dg["divergences"]), f"{dg['max_rhat']:.3f}",
                         f"{min(dg['min_ess_bulk'], dg['min_ess_tail']):.0f}"]
                tname = (lambda p: "tau") if study == "toy" else (lambda p: f"tau_{p}")
                for p in params:
                    t = dr[tname(p)]
                    lo, md, hi = np.quantile(t, [0.025, 0.5, 0.975])
                    cells.append(f"{md:.3f} [{lo:.3f}, {hi:.3f}]")
                for p in params:
                    cells.append(f"{np.mean(dr[tname(p)] < a + 0.02):.2f}")
                for p in params:
                    w = np.diff(_q(dr[p], [0.025, 0.975]), axis=0)[0]
                    red = 1 - w / base_w[p]
                    cells.append(f"{100 * red.mean():.0f}% [{100 * red.min():.0f}, {100 * red.max():.0f}]")
                if truth:
                    for p in params:
                        q = _q(dr[p])
                        c50 = np.mean((q[1] <= truth[p]) & (truth[p] <= q[3]))
                        c95 = np.mean((q[0] <= truth[p]) & (truth[p] <= q[4]))
                        miss = [str(i + 1) for i in np.where(~((q[0] <= truth[p]) & (truth[p] <= q[4])))[0]]
                        cells.append(f"{c50:.2f} / {c95:.2f}" + (f" (misses {', '.join(miss)})" if miss else ""))
                if study == "wk":
                    for p in params:
                        q, t = _q(dr[p]), res["star"][p]
                        cells.append(f"{np.mean((q[1] <= t) & (t <= q[3])):.2f} / "
                                     f"{np.mean((q[0] <= t) & (t <= q[4])):.2f}")
                for p in params:
                    shift = np.abs(np.median(dr[p], 0) - np.median(ref[p], 0)) / ref[p].std(0)
                    cells.append(f"{np.median(shift):.2f} / {shift.max():.2f}")
                lines.append("| " + " | ".join(cells) + " |")
        if any(k[3] == "refit" and k[0] == study for k in res["fits"]):
            lines.append("\nFits with divergences were refitted at adapt_delta 0.99; first-attempt divergences: "
                         + ", ".join(f"{k[1]} a={k[2]:g}: {v['diag']['divergences']}" for k, v in res["fits"].items()
                                     if k[0] == study and k[3] == "first" and v["diag"]["divergences"] > 0))
    return lines


def section6_tables() -> list[str]:
    s1 = pickle.load(open(RESULTS / "atau_section6_stage1.pkl", "rb"))
    s2 = pickle.load(open(RESULTS / "atau_section6_stage2.pkl", "rb"))
    alone = pickle.load(open(paths.RESULTS / "amortized" / "amortized_population_size.pkl", "rb"))["alone"]
    pops = s1["pops"]
    lines = ["\n### Section 6, amortized (reference run, seed 0)\n",
             "| M | a_tau | tau_R median [95%] | tau_C median [95%] | mu_R median [95%] | R mean width | "
             "R reduction vs alone | C mean width | C reduction vs alone | R coverage 50/95 (phys) | "
             "C coverage 50/95 (phys) | R coverage 50/95 (theta*) | C coverage 50/95 (theta*) | "
             "stage-1 draws/indiv. median (min) | half-draw shift: tau_R, tau_C, mu_R, mu_C (sd) | "
             "half-draw shift indiv. median (sd) | converged |",
             "|" + "---|" * 17]
    for n in (15, 50, 500):
        aw = {p: np.diff(alone[n]["q"][p][[0, -1]], axis=0)[0].mean() for p in ["R", "C"]}
        for a in A_TAUS:
            r, h = s2[(n, a, False)], s2[(n, a, True)]
            cells = [str(n), f"{a:g}"]
            for k in ["tau_R", "tau_C", "mu_R"]:
                lo, md, hi = np.quantile(r["psi"][k], [0.025, 0.5, 0.975])
                cells.append(f"{md:.3f} [{lo:.3f}, {hi:.3f}]")
            for p in ["R", "C"]:
                w = (r["q"][p][4] - r["q"][p][0]).mean()
                cells += [f"{w:.2f}", f"{100 * (1 - w / aw[p]):.0f}%"]
            for target in ["phys", "star"]:
                for j, p in enumerate(["R", "C"]):
                    t, q = pops[n][target][:, j], r["q"][p]
                    cells.append(f"{np.mean((q[1] <= t) & (t <= q[3])):.2f} / {np.mean((q[0] <= t) & (t <= q[4])):.2f}")
            cells.append(f"{np.median(r['ess']):.0f} ({np.min(r['ess']):.0f})")
            sh = [abs(np.median(h["psi"][k]) - np.median(r["psi"][k])) / np.std(r["psi"][k])
                  for k in ["tau_R", "tau_C", "mu_R", "mu_C"]]
            cells.append(", ".join(f"{x:.2f}" for x in sh))
            ind = np.concatenate([np.abs(h["q"][p][2] - r["q"][p][2]) / r["sd"][p] for p in ["R", "C"]])
            cells.append(f"{np.median(ind):.2f}")
            cells.append("yes" if r["converged"] and h["converged"] else "NO")
            lines.append("| " + " | ".join(cells) + " |")
    ref = s1["runs"]
    lines.append("\nReference run at a_tau = 1, as saved by stage 1 (to compare with Table 4): "
                 + "; ".join(f"M={n}: mu_R {np.quantile(ref[n]['psi']['mu_R'], 0.5):.3f} "
                             f"[{np.quantile(ref[n]['psi']['mu_R'], 0.025):.3f}, "
                             f"{np.quantile(ref[n]['psi']['mu_R'], 0.975):.3f}], {ref[n]['minutes']:.1f} min"
                             for n in (15, 50, 500)))
    return lines


def tables():
    lines = ["# a_tau sensitivity: tables (generated by atau_sensitivity.py)"]
    if (RESULTS / "atau_case.pkl").exists():
        lines += ["\n## Case studies (NUTS)"] + case_tables()
    if (RESULTS / "atau_section6_stage2.pkl").exists():
        lines += ["\n## Section 6"] + section6_tables()
    (RESULTS / "atau_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", choices=["case", "stage1", "stage2", "tables", "smoke"], required=True)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.part in ("stage1", "stage2"):
        import torch
        devices = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
    if args.part == "smoke":
        compile_all()
        d = toy_data()
        for key in STUDY["toy"]:
            r = run_fit(dict(label=key, model=key, data=d["population"], a_tau=0.5, keep=keep_vars(key),
                             **SETTINGS[key]))
            t = r["draws"]["tau"]
            print(key, r["diag"], "tau median", np.median(t), "min", t.min())
    elif args.part == "case":
        case_studies(args.workers)
    elif args.part == "stage1":
        section6_stage1(devices)
    elif args.part == "stage2":
        section6_stage2(devices)
    else:
        tables()
