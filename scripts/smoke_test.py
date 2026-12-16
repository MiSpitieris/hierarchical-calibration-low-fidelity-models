"""A quick check of the installation, in about a minute (``make smoke``). It writes nothing to the repository.

1. The package, its folders and CmdStan 2.32.
2. A short NUTS fit of the toy model with discrepancy (``stan/toy/toy_delta.stan``) for one simulated individual.
3. The stored results that the tables and figures are made from.
4. If torch and zuko are installed: the trained flow, loaded on the CPU, and stage 1 of the amortized scheme for one
   data set simulated from the stage-1 prior.
"""

from __future__ import annotations

import pickle
import sys
import time

import numpy as np


def step(title):
    print(f"\n== {title}", flush=True)


def main() -> int:
    start = time.time()
    step("package and CmdStan")
    import hiercal
    from hiercal import paths, stan_runner as sr
    from hiercal.rcompat import read_rds, round_index

    print("hiercal", hiercal.__version__, "| repository:", paths.ROOT)
    print("CmdStan:", sr.setup_cmdstan())

    step("a short fit of the toy model with discrepancy")
    rng = np.random.default_rng(1)
    x = np.tile(np.linspace(0.11, 3.01, 10), 3) + 0.2
    y = 3.5 * np.exp(-1.2 * (x - 0.2)) + 2.0 + rng.normal(0, 0.3, x.size)
    fit = sr.stan("stan/toy/toy_delta.stan", dict(x=x, y=y, N=x.size, x_pred=x, N_pred=x.size), chains=2, iter=400,
                  seed=1)
    u = fit.stan_variable("u")
    print(f"u: median {np.median(u):.2f}, 95% interval [{np.quantile(u, 0.025):.2f}, {np.quantile(u, 0.975):.2f}] "
          f"(true 1.2), {int(np.sum(fit.divergences))} divergent transitions")
    assert 0 < np.median(u) < 5

    step("stored results")
    stored = [paths.RESULTS / "case_studies" / "post_wk2_sim.pkl",
              paths.RESULTS / "amortized" / "amortized_replicates.pkl",
              paths.RESULTS / "amortized" / "amortized_population_size.pkl",
              paths.RESULTS / "sensitivity" / "atau_case.pkl",
              paths.RESULTS / "sensitivity" / "atau_section6_stage2.pkl"]
    for path in stored:
        with open(path, "rb") as handle:
            pickle.load(handle)
        print("loaded", path.relative_to(paths.ROOT))
    for n in (15, 50):
        np.load(paths.RESULTS / "amortized" / f"nuts_paper_prior_{n}.npz")
    read_rds(paths.DATA / "data_trial.rds")
    print("loaded the NUTS references and the trial data")

    step("the amortized scheme")
    try:
        import torch
        import zuko  # noqa: F401
    except ImportError:
        print("torch or zuko is not installed: skipped (pip install -e '.[amortized]')")
    else:
        from hiercal import amortized as wa

        est = wa.load_estimator(paths.RESULTS / "amortized" / "flow_wk2_delta_range6.pt", "cpu")
        d = read_rds(paths.DATA / "Inflow_time.rds")
        time_grid = d["time"].to_numpy()
        tP = torch.as_tensor(np.tile(time_grid[round_index(len(time_grid), 12)], 2))
        tI = torch.as_tensor(np.tile(time_grid[round_index(len(time_grid), 14)], 2))
        torch.manual_seed(1)  # the flow draws from torch's global random state
        gen = torch.Generator(device="cpu").manual_seed(1)
        z = wa.sample_prior(1, gen, device="cpu")
        z, yy = wa.simulate(z, tP, tI, gen)
        res = wa.stage1(est, yy[0], tP, tI, n_proposals=2000, n_keep=500, rng=np.random.default_rng(1), generator=gen)
        print(f"stage 1 on the CPU: Pareto k-hat {res['khat']:.2f}, {res['draws'].shape[0]} draws "
              f"({res['proposal']} proposal)")

    print(f"\nsmoke test passed in {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
