"""Amortized two-stage inference for hierarchical WK2 PI-GP models.

The parts of the scheme (Sections 4 and 7 of the paper):

1. a conditional normalizing flow q(z | y) for one individual's posterior under a
   broad prior p1, trained on simulations from the model (GPU);
2. importance sampling with the exact PI-GP likelihood, which turns the flow's
   draws into exact draws from p1(z | y), with Pareto k-hat as the check and
   adaptive importance sampling (or NUTS) when the flow's proposal is poor;
3. stage 2 for the hierarchical model from the stage-1 draws, without evaluating
   the likelihood: ``stage2_collapsed`` samples the population parameters from
   their marginal posterior, estimated from the stage-1 draws, and then each
   individual (``stage2`` is the Gibbs version of Lunn et al. 2013, which mixes
   poorly when the population spread is small). Its chains run until R-hat and
   ESS pass. Stage 2 is consistent as the number of stage-1 draws grows, not
   exact: ``ess_per_individual`` is its diagnostic;
4. ``fit_population``: iterated focusing of the stage-1 prior on the population,
   so that enough stage-1 draws fall where a tight population puts its mass;
5. anchors: ``anchor_population`` learns the population spread from a few
   individuals with measured physical values, which stage 2 then takes as given
   (a cut), and ``anchor_correct`` removes the bias of the population centre;
6. ``population="paper"`` (``stage2_collapsed``, ``fit_population``,
   ``sample_hierarchical``): R and C follow the paper's population prior, a
   half-normal that starts at mu with mu ~ U(0.5, 2) and tau ~ U(1, 2), instead of a
   normal on the logit scale (``POPULATIONS``). Its upper tail needs a wider p1 range
   of R and C than the paper's individual models use (``set_phys_range``); every
   flow records the range it was trained on, ``load_estimator`` restores it and
   ``stage1`` refuses a flow trained on another range. The Gibbs ``stage2`` and the
   anchor functions support the normal population only.

The per-individual model is the paper's WK2 PI-GP with a pressure discrepancy
(``stan/wk2/WK2_delta.stan``): squared-exponential kernels exp(-d^2 / rho^2),
mean mu_wk2 for pressure and mu_wk2 / R for flow. The prior p1 is the paper's
individual prior except for mu_wk2 ~ N(110, 30^2), which replaces the
data-dependent N(mean(y_P), 20^2). Parameters are handled on an unconstrained
scale z (columns in the order of ``PARAMS``).
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import zuko
from scipy.special import logsumexp

from .paths import BUILD, STAN  # noqa: E402

STAN_DIR = STAN / "amortized"
BUILD_DIR = BUILD / "amortized"

PARAMS = ["R", "C", "rho", "alpha", "rho_d", "alpha_d", "mu_wk2", "sigmaP", "sigmaI"]
PHYS_RANGE = (0.5, 3.0)   # support of R and C under p1, as in the paper's individual models (see set_phys_range)
LEGACY_RANGE = (0.5, 3.0)  # the range of every flow saved before flows recorded their range
NOISE_MAX = 20.0          # sigmaP, sigmaI ~ U(0, 20)
RHO_MIN = 0.05            # lower bound of the PI-GP length scale
MU_PRIOR = (110.0, 30.0)  # mu_wk2 ~ N(110, 30^2)
HALF_NORMAL_SD = {"rho": 1 / 3, "alpha": 20.0, "rho_d": 1 / 3, "alpha_d": 20.0}

# Hierarchical part: which parameters are pooled, their scale z, and the
# hyperpriors mu ~ N(m0, s0^2), tau ~ half-normal(0, t0).
POOLED = {  # name: (m0, s0, t0)
    "R": (0.0, 1.5, 0.5),
    "C": (0.0, 1.5, 0.5),
    "rho_d": (math.log(0.2), 1.0, 0.5),
    "alpha_d": (math.log(10.0), 1.0, 0.5),
}
POOLED_IDX = [PARAMS.index(p) for p in POOLED]

# Population families of the pooled parameters (``population`` of stage2_collapsed and fit_population).
# "normal": N(mu, tau^2) on the z scale, with the hyperpriors of POOLED.
# "range": the paper's prior for R and C (stan/wk2/WK2_shared_delta.stan): x = mu + tau |nu|, nu ~ N(0, 1), on
# the natural scale, a half-normal that starts at mu, with mu ~ U(RANGE_HYPER["mu"]) and tau ~ U(RANGE_HYPER["tau"])
# and no upper bound. Under p1, x is limited to PHYS_RANGE; stage 2 reports the population mass that this cuts off.
POPULATIONS = {
    "logit-normal": {p: "normal" for p in POOLED},
    "paper": {"R": "range", "C": "range", "rho_d": "normal", "alpha_d": "normal"},
}
RANGE_HYPER = {"mu": (0.5, 2.0), "tau": (1.0, 2.0)}

_LOG_2PI = math.log(2 * math.pi)


def set_phys_range(lo: float, hi: float) -> None:
    """Set the support (lo, hi) of R and C under p1. A flow only works with the range it was trained on: the
    range is recorded in ``Estimator.config``, set by ``load_estimator`` and checked by ``stage1``."""

    global PHYS_RANGE
    PHYS_RANGE = (float(lo), float(hi))


def stan_model(name: str):
    """Compile ``stan/amortized/<name>.stan`` (with its #include files) in a git-ignored build directory."""

    import hashlib

    import cmdstanpy

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for source in sorted(STAN_DIR.iterdir()):
        target = BUILD_DIR / source.name
        if not target.exists() or target.read_bytes() != source.read_bytes():
            shutil.copyfile(source, target)
        digest.update(source.read_bytes())
    stamp = BUILD_DIR / f"{name}.sources"
    stale = not (BUILD_DIR / name).exists() or not stamp.exists() or stamp.read_text() != digest.hexdigest()
    model = cmdstanpy.CmdStanModel(stan_file=str(BUILD_DIR / f"{name}.stan"), force_compile=stale,
                                   stanc_options={"include-paths": [str(BUILD_DIR)]})
    stamp.write_text(digest.hexdigest())
    return model


# --------------------------------------------------------------------------- transforms and prior p1

def to_theta(z: torch.Tensor) -> torch.Tensor:
    """Unconstrained z (..., 9) -> natural parameters (..., 9)."""

    lo, hi = PHYS_RANGE
    zR, zC, zr, za, zrd, zad, zm, zsp, zsi = z.unbind(-1)
    return torch.stack([
        lo + (hi - lo) * torch.sigmoid(zR),
        lo + (hi - lo) * torch.sigmoid(zC),
        RHO_MIN + torch.exp(zr),
        torch.exp(za),
        torch.exp(zrd),
        torch.exp(zad),
        zm,
        NOISE_MAX * torch.sigmoid(zsp),
        NOISE_MAX * torch.sigmoid(zsi),
    ], -1)


def to_z(theta: torch.Tensor) -> torch.Tensor:
    lo, hi = PHYS_RANGE
    R, C, rho, alpha, rho_d, alpha_d, mu, sP, sI = theta.unbind(-1)
    logit = lambda u: torch.log(u) - torch.log1p(-u)
    return torch.stack([
        logit((R - lo) / (hi - lo)), logit((C - lo) / (hi - lo)), torch.log(rho - RHO_MIN), torch.log(alpha),
        torch.log(rho_d), torch.log(alpha_d), mu, logit(sP / NOISE_MAX), logit(sI / NOISE_MAX),
    ], -1)


def _log_logistic(z):  # density of z = logit(U), U ~ U(0, 1)
    return -torch.nn.functional.softplus(-z) - torch.nn.functional.softplus(z)


def _log_half_normal(x, sd):
    return math.log(2) - 0.5 * _LOG_2PI - math.log(sd) - 0.5 * (x / sd) ** 2


def log_prior_components(z: torch.Tensor) -> torch.Tensor:
    """log p1 of every component on the z scale (..., 9), Jacobians included."""

    rho = RHO_MIN + torch.exp(z[..., 2])
    # rho ~ N(0, 1/3) truncated to (RHO_MIN, inf)
    trunc = math.log(0.5 * math.erfc(RHO_MIN / HALF_NORMAL_SD["rho"] / math.sqrt(2)))
    parts = [
        _log_logistic(z[..., 0]),
        _log_logistic(z[..., 1]),
        _log_half_normal(rho, HALF_NORMAL_SD["rho"]) - math.log(2) - trunc + z[..., 2],
        _log_half_normal(torch.exp(z[..., 3]), HALF_NORMAL_SD["alpha"]) + z[..., 3],
        _log_half_normal(torch.exp(z[..., 4]), HALF_NORMAL_SD["rho_d"]) + z[..., 4],
        _log_half_normal(torch.exp(z[..., 5]), HALF_NORMAL_SD["alpha_d"]) + z[..., 5],
        -0.5 * _LOG_2PI - math.log(MU_PRIOR[1]) - 0.5 * ((z[..., 6] - MU_PRIOR[0]) / MU_PRIOR[1]) ** 2,
        _log_logistic(z[..., 7]),
        _log_logistic(z[..., 8]),
    ]
    return torch.stack(parts, -1)


def log_prior(z: torch.Tensor) -> torch.Tensor:
    return log_prior_components(z).sum(-1)


def sample_prior(n: int, generator: torch.Generator, device="cuda") -> torch.Tensor:
    """Draws of z from p1 (float64)."""

    kw = dict(device=device, dtype=torch.float64)
    u = torch.rand(n, 9, generator=generator, **kw).clamp(1e-12, 1 - 1e-12)
    half = lambda sd, uu: sd * math.sqrt(2) * torch.erfinv(uu)  # half-normal quantile
    theta = torch.empty(n, 9, **kw)
    lo, hi = PHYS_RANGE
    theta[:, 0] = lo + (hi - lo) * u[:, 0]
    theta[:, 1] = lo + (hi - lo) * u[:, 1]
    # truncated half-normal for rho: invert the CDF on (RHO_MIN, inf)
    p0 = math.erf(RHO_MIN / HALF_NORMAL_SD["rho"] / math.sqrt(2))
    theta[:, 2] = half(HALF_NORMAL_SD["rho"], p0 + (1 - p0) * u[:, 2]).clamp_min(RHO_MIN * (1 + 1e-9))
    theta[:, 3] = half(HALF_NORMAL_SD["alpha"], u[:, 3])
    theta[:, 4] = half(HALF_NORMAL_SD["rho_d"], u[:, 4])
    theta[:, 5] = half(HALF_NORMAL_SD["alpha_d"], u[:, 5])
    theta[:, 6] = MU_PRIOR[0] + MU_PRIOR[1] * math.sqrt(2) * torch.erfinv(2 * u[:, 6] - 1)
    theta[:, 7] = NOISE_MAX * u[:, 7]
    theta[:, 8] = NOISE_MAX * u[:, 8]
    return to_z(theta)


# --------------------------------------------------------------------------- the PI-GP model

def covariance(theta: torch.Tensor, tP: torch.Tensor, tI: torch.Tensor) -> torch.Tensor:
    """Covariance of (pressure at tP, flow at tI) for parameters theta (B, 9): (B, n, n)."""

    R, C, rho, alpha, rho_d, alpha_d, _, sP, sI = (x[:, None, None] for x in theta.unbind(-1))
    dPP = tP[:, None] - tP[None, :]
    dPI = tP[:, None] - tI[None, :]
    dII = tI[:, None] - tI[None, :]
    ir2 = rho ** -2
    a2 = alpha ** 2
    KPP = a2 * torch.exp(-dPP ** 2 * ir2) + alpha_d ** 2 * torch.exp(-dPP ** 2 / rho_d ** 2)
    KPI = a2 * torch.exp(-dPI ** 2 * ir2) * (1 / R + 2 * C * dPI * ir2)          # Cov(P(t), Q(t'))
    KII = a2 * torch.exp(-dII ** 2 * ir2) * (R ** -2 + C ** 2 * (2 * ir2 - 4 * dII ** 2 * ir2 ** 2))
    K = torch.cat([torch.cat([KPP, KPI], -1), torch.cat([KPI.transpose(-1, -2), KII], -1)], -2)
    noise = torch.cat([sP.squeeze(-1).expand(-1, tP.numel()) ** 2, sI.squeeze(-1).expand(-1, tI.numel()) ** 2], -1)
    return K + torch.diag_embed(noise)


def mean(theta: torch.Tensor, nP: int, nI: int) -> torch.Tensor:
    R, mu = theta[:, 0:1], theta[:, 6:7]
    return torch.cat([mu.expand(-1, nP), (mu / R).expand(-1, nI)], -1)


def log_lik(z: torch.Tensor, y: torch.Tensor, tP: torch.Tensor, tI: torch.Tensor, chunk: int = 50_000) -> torch.Tensor:
    """Exact Gaussian log-likelihood of data y (n,) or (B, n) at parameters z (B, 9)."""

    out = []
    for s in range(0, z.shape[0], chunk):
        th = to_theta(z[s:s + chunk])
        K = covariance(th, tP, tI)
        L, info = torch.linalg.cholesky_ex(K)
        yy = y[s:s + chunk] if y.dim() == 2 else y
        r = (yy - mean(th, tP.numel(), tI.numel())).unsqueeze(-1)
        a = torch.linalg.solve_triangular(L, r, upper=False).squeeze(-1)
        ll = -0.5 * (a ** 2).sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1) - 0.5 * K.shape[-1] * _LOG_2PI
        out.append(torch.where(info == 0, ll, torch.full_like(ll, -math.inf)))
    return torch.cat(out)


def simulate(z: torch.Tensor, tP: torch.Tensor, tI: torch.Tensor, generator: torch.Generator,
             chunk: int = 50_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Data y ~ N(mean, K) for every row of z; rows whose covariance fails are dropped."""

    ys, keep = [], []
    for s in range(0, z.shape[0], chunk):
        th = to_theta(z[s:s + chunk])
        L, info = torch.linalg.cholesky_ex(covariance(th, tP, tI))
        eps = torch.randn(th.shape[0], L.shape[-1], 1, generator=generator, device=z.device, dtype=z.dtype)
        ys.append(mean(th, tP.numel(), tI.numel()) + (L @ eps).squeeze(-1))
        keep.append(info == 0)
    y, ok = torch.cat(ys), torch.cat(keep)
    ok &= torch.isfinite(y).all(-1)
    return z[ok], y[ok]


# --------------------------------------------------------------------------- the flow

def data_features(y: torch.Tensor, nP: int = 24, nI: int = 28) -> torch.Tensor:
    """Re-express data made of two replicate cycles (pressure then flow).

    Returns the replicate means and half-differences of pressure and flow (an
    invertible map of y) and the log RMS of the two sets of differences, which
    carry the noise levels directly.
    """

    P, Q = y[..., :nP], y[..., nP:nP + nI]
    P1, P2 = P[..., :nP // 2], P[..., nP // 2:]
    Q1, Q2 = Q[..., :nI // 2], Q[..., nI // 2:]
    dP, dQ = (P1 - P2) / 2, (Q1 - Q2) / 2
    rms = lambda d: torch.log(torch.sqrt((d ** 2).mean(-1, keepdim=True)) + 1e-3)
    return torch.cat([(P1 + P2) / 2, dP, (Q1 + Q2) / 2, dQ, rms(dP), rms(dQ)], -1)


class Estimator(torch.nn.Module):
    """q(z | y): an MLP embedding of standardized data features and a neural spline flow."""

    def __init__(self, f_shift, f_scale, z_shift, z_scale, embed=64, transforms=6, hidden=(256, 256),
                 phys_range=None):
        super().__init__()
        # phys_range: the range of R and C the flow is trained on (the current PHYS_RANGE by default)
        self.config = dict(embed=embed, transforms=transforms, hidden=tuple(hidden),
                           phys_range=tuple(float(v) for v in (phys_range or PHYS_RANGE)))
        for name, v in dict(f_shift=f_shift, f_scale=f_scale, z_shift=z_shift, z_scale=z_scale).items():
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32))
        n = self.f_shift.numel()
        self.embed = torch.nn.Sequential(torch.nn.Linear(n, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256),
                                         torch.nn.SiLU(), torch.nn.Linear(256, embed))
        self.flow = zuko.flows.NSF(features=9, context=embed, transforms=transforms, hidden_features=hidden)

    @classmethod
    def from_simulations(cls, z, y, **kwargs):
        """Build an estimator whose standardization comes from simulated (z, y)."""
        f = data_features(y.float())
        return cls(f.mean(0), f.std(0), z.float().mean(0), z.float().std(0), **kwargs)

    def _context(self, y):
        return self.embed((data_features(y.float()) - self.f_shift) / self.f_scale)

    def log_prob(self, z, y):
        """log q(z | y) on the z scale (float32 inside, float64 out)."""
        zs = (z.float() - self.z_shift) / self.z_scale
        return (self.flow(self._context(y)).log_prob(zs) - torch.log(self.z_scale).sum()).double()

    @torch.no_grad()
    def sample_and_log_prob(self, y, n):
        """n draws of z for one data set y (n_obs,), with their log q."""
        dist = self.flow(self._context(y.unsqueeze(0)))
        zs, lq = dist.rsample_and_log_prob((n,))
        zs, lq = zs[:, 0], lq[:, 0]
        return (zs * self.z_scale + self.z_shift).double(), (lq - torch.log(self.z_scale).sum()).double()


def train(estimator, draw, validation, epochs=30, per_epoch=1_000_000, batch=4096, lr=1e-3, patience=6, log=print):
    """Maximum likelihood training (forward KL) on fresh simulations every epoch.

    ``draw(n)`` returns n new simulated pairs (z, y); ``validation`` is a fixed
    (z, y) set used for early stopping. Returns the validation losses.
    """

    z_va, y_va = validation
    opt = torch.optim.AdamW(estimator.parameters(), lr=lr)
    steps_per_epoch = per_epoch // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    best, best_state, bad, history = math.inf, None, 0, []
    for epoch in range(epochs):
        start = time.time()
        z_tr, y_tr = draw(per_epoch)
        z_tr, y_tr = z_tr.float(), y_tr.float()
        estimator.train()
        # simulate() drops rows whose covariance fails, so an epoch can hold fewer pairs than requested
        for i in range(min(steps_per_epoch, z_tr.shape[0] // batch)):
            idx = slice(i * batch, (i + 1) * batch)
            loss = -estimator.log_prob(z_tr[idx], y_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(estimator.parameters(), 5.0)
            opt.step()
            sched.step()
        estimator.eval()
        with torch.no_grad():
            val = -torch.cat([estimator.log_prob(z_va[s:s + 16384], y_va[s:s + 16384])
                              for s in range(0, z_va.shape[0], 16384)]).mean().item()
        history.append(val)
        log(f"epoch {epoch + 1:3d}: validation loss {val:.4f} ({time.time() - start:.0f} s)")
        if val < best - 1e-3:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in estimator.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    estimator.load_state_dict(best_state)
    return history


# --------------------------------------------------------------------------- stage 1: importance sampling

def pareto_khat(log_w: np.ndarray) -> float:
    """Pareto k-hat of importance weights (PSIS, Vehtari et al.; the gpdfit of the loo package)."""

    s = log_w.size
    m = int(math.ceil(min(0.2 * s, 3 * math.sqrt(s))))
    lw = np.sort(log_w - log_w.max())
    cutoff = lw[-m - 1]
    x = np.exp(lw[-m:]) - np.exp(cutoff)
    x = x[x > 0]
    if x.size < 5:
        return -math.inf
    n = x.size
    grid = 30 + int(math.floor(math.sqrt(n)))
    jj = np.arange(1, grid + 1)
    xstar = x[int(math.floor(n / 4 + 0.5)) - 1]
    theta = 1 / x[-1] + (1 - np.sqrt(grid / (jj - 0.5))) / 3 / xstar
    kk = np.array([np.mean(np.log1p(-t * x)) for t in theta])
    l_theta = n * (np.log(-theta / kk) - kk - 1)
    w_theta = np.exp(l_theta - logsumexp(l_theta))
    theta_hat = np.sum(theta * w_theta)
    k = np.mean(np.log1p(-theta_hat * x))
    return float(k * n / (n + 10) + 10 * 0.5 / (n + 10))


def _weights(lw: torch.Tensor):
    lw = lw.cpu().numpy()
    lw[~np.isfinite(lw)] = -np.inf
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return lw, w, 1 / np.sum(w ** 2), pareto_khat(lw[np.isfinite(lw)])


def _student_t(mean, cov, df, n, generator):
    """n draws from a multivariate Student-t (integer df) and a function for its log density."""

    d = mean.numel()
    L = torch.linalg.cholesky(cov)
    eps = torch.randn(n, d, generator=generator, device=mean.device, dtype=mean.dtype)
    chi2 = (torch.randn(n, int(df), generator=generator, device=mean.device, dtype=mean.dtype) ** 2).sum(1)
    z = mean + (eps @ L.T) * torch.sqrt(df / chi2)[:, None]
    const = (math.lgamma((df + d) / 2) - math.lgamma(df / 2) - 0.5 * d * math.log(df * math.pi)
             - torch.log(torch.diagonal(L)).sum())

    def log_pdf(x):
        u = torch.linalg.solve_triangular(L, (x - mean).T, upper=False)
        return const - 0.5 * (df + d) * torch.log1p((u ** 2).sum(0) / df)

    return z, log_pdf


class FocusedPrior:
    """A stage-1 prior concentrated where the population puts its mass.

    Normal on the z scale for the focused pooled components (``center``, ``scale``:
    one value per entry of ``POOLED``), p1 for the others. ``focused`` (one boolean
    per entry of ``POOLED``, all by default) selects the pooled components to focus;
    the unfocused ones keep p1, and their ``center`` and ``scale`` are ignored. Used
    for a second round of stage 1 once a first pass of stage 2 has located the
    population.
    """

    def __init__(self, center, scale, focused=None):
        self.focused = np.ones(len(POOLED), dtype=bool) if focused is None else np.asarray(focused, dtype=bool)
        self.center = np.where(self.focused, np.asarray(center, dtype=float), 0.0)
        self.scale = np.where(self.focused, np.asarray(scale, dtype=float), 1.0)

    def _pooled(self, z):
        """Log density of the pooled components of z (..., 9), per component (..., P)."""
        zp = z[..., POOLED_IDX]
        if isinstance(zp, torch.Tensor):
            c = torch.as_tensor(self.center, device=zp.device, dtype=zp.dtype)
            s = torch.as_tensor(self.scale, device=zp.device, dtype=zp.dtype)
            normal = -0.5 * ((zp - c) / s) ** 2 - torch.log(s) - 0.5 * _LOG_2PI
            if self.focused.all():
                return normal
            p1 = log_prior_components(z)[..., POOLED_IDX]
            return torch.where(torch.as_tensor(self.focused, device=zp.device), normal, p1)
        normal = -0.5 * ((zp - self.center) / self.scale) ** 2 - np.log(self.scale) - 0.5 * _LOG_2PI
        if self.focused.all():
            return normal
        p1 = log_prior_components(torch.as_tensor(z)).numpy()[..., POOLED_IDX]
        return np.where(self.focused, normal, p1)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        comps = log_prior_components(z)
        comps[..., POOLED_IDX] = self._pooled(z)
        return comps.sum(-1)

    def pooled_log_prob(self, z: np.ndarray) -> np.ndarray:
        """Log density of the pooled components, per component (numpy, for stage 2)."""
        return self._pooled(z)


def stage1(estimator, y, tP, tI, n_proposals=20_000, n_keep=5_000, rng=None, generator=None,
           max_khat=0.7, rounds=2, df=5, flow_share=0.3, prior=None, init=None):
    """Importance-sampled draws from prior(z | y) ∝ p(y | z) prior(z) for one individual.

    ``prior`` defaults to p1. Without ``init``, the flow's draws are reweighted
    with the exact likelihood first. If Pareto k-hat exceeds ``max_khat`` (or if
    ``init``, approximate draws of the target, is given), rounds of adaptive
    importance sampling follow: a multivariate Student-t is fitted to the
    (weighted) draws and the proposal becomes a defensive mixture of that t and
    the flow. Returns a dict with the resampled draws (n_keep, 9), the plain flow
    draws (None when ``init`` is given), k-hat, the effective sample size and the
    proposal used.
    """

    config = getattr(estimator, "config", None)
    flow_range = tuple((config if isinstance(config, dict) else {}).get("phys_range", LEGACY_RANGE))
    if flow_range != PHYS_RANGE:
        raise ValueError(f"the flow was trained with R and C in {flow_range}, but PHYS_RANGE is {PHYS_RANGE} "
                         "(see set_phys_range and load_estimator)")
    rng = np.random.default_rng() if rng is None else rng
    log_p = log_prior if prior is None else prior.log_prob
    y32 = y.float()
    if init is None:
        z, lq = estimator.sample_and_log_prob(y32, n_proposals)
        flow_draws = z[:n_keep]
        lw, w, ess, khat = _weights(log_lik(z, y, tP, tI) + log_p(z) - lq)
        proposal = "flow"
    else:
        z = torch.as_tensor(init, device=y.device, dtype=torch.float64)
        flow_draws = None
        w, ess, khat, proposal = np.full(z.shape[0], 1 / z.shape[0]), float(z.shape[0]), math.inf, "from init"
    for r in range(rounds):
        if khat <= max_khat:
            break
        wt = torch.as_tensor(w, device=z.device, dtype=z.dtype)
        m = wt @ z
        cov = ((z - m) * wt[:, None]).T @ (z - m) + 1e-6 * torch.eye(9, device=z.device, dtype=z.dtype)
        n_flow = int(flow_share * n_proposals)
        zt, log_t = _student_t(m, 1.5 * cov, df, n_proposals - n_flow, generator)
        zf, _ = estimator.sample_and_log_prob(y32, n_flow)
        z = torch.cat([zt, zf])
        with torch.no_grad():
            lq_flow = torch.cat([estimator.log_prob(z[s:s + 8192], y32[None].expand(min(8192, z.shape[0] - s), -1))
                                 for s in range(0, z.shape[0], 8192)])
        lq = torch.logsumexp(torch.stack([math.log(flow_share) + lq_flow, math.log(1 - flow_share) + log_t(z)]), 0)
        lw, w, ess, khat = _weights(log_lik(z, y, tP, tI) + log_p(z) - lq)
        proposal = "adapted" if init is None else "focused"
    idx = rng.choice(w.size, size=n_keep, replace=True, p=w)
    return dict(draws=z[idx], flow_draws=flow_draws, khat=khat, ess=ess, proposal=proposal)


# --------------------------------------------------------------------------- stage 2: collapsed

HMC_DEFAULTS = dict(n_leap=10, iterations=1000, max_iterations=8000, delta=0.8)  # stage2_collapsed(sampler="hmc")


def _log_ratio_fn(zp: torch.Tensor, lp1: torch.Tensor, rc: list):
    """The population density of stage 2 relative to the stage-1 prior.

    ``zp``: stage-1 draws of the pooled components on the z scale (N, S, P);
    ``lp1``: log p1' of those components (N, S); ``rc``: the components with the
    paper's range prior, the others are normal on the z scale. Returns a function of
    (mu, tau), each (rows, P), giving log p_hier(z_mj | psi) - log p1'(z_mj) as
    (rows, N, S), and the draws on the scale of the population (natural for ``rc``).
    For a range component, p_hier on the z scale is the half-normal density of
    x = lo + (hi - lo) sigmoid(z) times |dx/dz|, and -inf below mu.
    """

    N, S, P = zp.shape
    lo, hi = PHYS_RANGE
    w = zp
    if rc:  # natural scale for the range components, and the constant part of their log ratio
        w = zp.clone()
        w[..., rc] = lo + (hi - lo) * torch.sigmoid(zp[..., rc])
        # log 2 of the half-normal and log |dx/dz| of every range component, minus log p1'
        const = (len(rc) * math.log(2) + (math.log(hi - lo) + _log_logistic(zp[..., rc])).sum(-1)
                 - lp1).reshape(1, N * S)
        x_rng = w[..., rc].reshape(N * S, len(rc))

    center = w.mean((0, 1))                              # centring keeps the expanded quadratic below accurate
    zc = (w - center).reshape(N * S, P)
    features = torch.cat([zc ** 2, zc], 1)                                                 # (N S, 2P)

    def log_ratio(mu, tau):  # log p_hier(z_mj | psi) - log p1'(z_mj) for each row of psi: (rows, N, S)
        prec, m = tau ** -2, mu - center
        # sum_p (z_p - mu_p)^2 / tau_p^2, expanded into one matrix product
        quad = torch.cat([prec, -2 * prec * m], 1) @ features.T + (prec * m ** 2).sum(1, keepdim=True)
        if not rc:
            return (-0.5 * quad - torch.log(tau).sum(1, keepdim=True) - 0.5 * P * _LOG_2PI).view(-1, N, S) - lp1[None]
        out = -0.5 * quad - torch.log(tau).sum(1, keepdim=True) - 0.5 * P * _LOG_2PI + const
        below = (x_rng[None] < mu[:, None, rc]).any(-1)            # outside the support x >= mu of the half-normal
        return out.masked_fill(below, -math.inf).view(-1, N, S)

    return log_ratio, w

def _diagnostics(psi: np.ndarray, group: np.ndarray, cols: list):
    """Rank-normalized split R-hat, bulk ESS and tail ESS (Vehtari et al. 2021) of the
    columns ``cols`` of ``psi`` (chains, draws, K). Chains with the same ``group``
    share a target (the same cut values of tau): R-hat is computed within each group
    and the largest is returned, and the ESS are summed over the groups."""

    from arviz_stats.base import array_stats

    rhat, bulk, tail = [], [], []
    for g in np.unique(group):
        x = psi[group == g][:, :, cols]
        rhat.append(array_stats.rhat(x, chain_axis=0, draw_axis=1))
        bulk.append(array_stats.ess(x, chain_axis=0, draw_axis=1, method="bulk"))
        tail.append(array_stats.ess(x, chain_axis=0, draw_axis=1, method="tail", prob=(0.05, 0.95)))
    return np.nan_to_num(np.max(rhat, 0), nan=np.inf), np.sum(bulk, 0), np.sum(tail, 0)


def stage2_collapsed(draws: np.ndarray, prior=None, iterations=20_000, warmup=5_000, chains=4, thin=10,
                     seed=0, device="cuda", tau_prior=None, cut_chains=4, rhat_max=1.01, ess_min=400,
                     max_iterations=160_000, sampler="rw", hmc_options=None, population="logit-normal"):
    """Population parameters from stage-1 draws, with the individuals integrated out.

    ``population`` selects the population family of each pooled parameter
    (``POPULATIONS``). With "paper", R and C follow the paper's prior, a half-normal
    on the natural scale that starts at mu, with mu ~ U(0.5, 2) and tau ~ U(1, 2):
    the random walk then runs on logit(mu) and logit(tau) of their intervals, the
    psi draws of R and C are returned on the natural scale, and
    ``support_mass_above`` gives, per such parameter, the largest population mass
    above the upper end of PHYS_RANGE over the psi draws (the part of the prior that
    p1 cannot represent). "paper" needs the random-walk sampler and no ``tau_prior``
    for R and C.

    For each individual m with stage-1 draws z_mj under the stage-1 prior p1'
    (p1, or a ``FocusedPrior``), p(y_m | psi) / p1'(y_m) is estimated by the mean
    of p_hier(z_mj | psi) / p1'(z_mj) over j (pooled components only; the others
    cancel). Adaptive random-walk Metropolis on (mu, log tau) samples psi from this
    estimated marginal posterior, and each individual is then drawn from its
    stage-1 draws with weights p_hier(z | psi) / p1'(z). No likelihood is
    evaluated. Returns the psi draws, the individuals' draws, the convergence
    diagnostics of psi and the effective number of stage-1 draws behind each
    individual.

    ``tau_prior`` maps pooled names to the prior of their population spread tau:
    ``("halfnormal", scale)`` (the default, with the scale from ``POOLED``),
    ``("lognormal", median, sd)``, ``("fixed", value)`` or ``("cut", values)``. With
    ``"cut"``, tau is not learned from these data: psi is sampled conditionally on
    each of the values, which represent a distribution of tau learned elsewhere (for
    example from anchor individuals, ``anchor_population``), and the draws are
    pooled. This is a cut distribution (Liu, Bayarri & Berger 2009; Plummer 2015).
    All cut components need the same number of values, paired by position. Each
    value gets ``cut_chains`` chains; without cut values there are ``chains``.

    Convergence: after ``warmup`` iterations of adaptation, the chains run in
    blocks, the first of ``iterations - warmup`` iterations. While a free component
    has a rank-normalized R-hat above ``rhat_max`` (within each group of chains
    that share cut values) or a bulk or tail ESS below ``ess_min``, the proposal is
    re-adapted from the last block and a new block, as long as all earlier ones
    together, is run, up to ``max_iterations`` in total. Only the last block is
    kept (the earlier ones count as warm-up), thinned to as many draws as the first.

    ``sampler="hmc"`` replaces the random walk by Hamiltonian Monte Carlo on the same
    target, with gradients by autograd: Stan's warm-up (500 iterations, a mass
    matrix per group of chains, step sizes per chain by dual averaging), then blocks
    as above, the first of ``hmc_options["iterations"]`` iterations
    (``HMC_DEFAULTS`` gives the defaults, including the target acceptance rate
    ``delta`` of the step-size adaptation). With HMC, ``thin`` is 1 and
    ``max_iterations`` comes from ``hmc_options``; the arguments of that name are
    not used.
    """

    gen = torch.Generator(device=device).manual_seed(seed)
    N, S, _ = draws.shape
    names = list(POOLED)
    P = len(names)
    dt = dict(device=device, dtype=torch.float64)
    zp = torch.as_tensor(draws[:, :, POOLED_IDX], **dt)                                   # (N, S, P)
    lp1 = (log_prior_components(torch.as_tensor(draws)).numpy()[:, :, POOLED_IDX] if prior is None
           else prior.pooled_log_prob(draws)).sum(-1)
    lp1 = torch.as_tensor(lp1, **dt)                                                      # (N, S)
    m0, s0 = (torch.as_tensor([POOLED[p][k] for p in names], **dt) for k in range(2))
    spec = {p: ("halfnormal", POOLED[p][2]) for p in names} | dict(tau_prior or {})
    kind = [spec[p][0] for p in names]
    is_half = torch.as_tensor([k == "halfnormal" for k in kind], device=device)
    is_logn = torch.as_tensor([k == "lognormal" for k in kind], device=device)
    given = {c: np.atleast_1d(np.asarray(spec[p][1], dtype=float))
             for c, p in enumerate(names) if kind[c] in ("fixed", "cut")}                 # taus not learned here
    M = max((v.size for v in given.values()), default=1)
    if any(v.size not in (1, M) for v in given.values()):
        raise ValueError("all cut components need the same number of values")
    group = np.repeat(np.arange(M), chains if M == 1 else cut_chains)    # the set of given taus of each chain
    n_chains = group.size
    gidx = torch.as_tensor(group, device=device)
    a = torch.as_tensor([spec[p][1] if kind[c] in ("halfnormal", "lognormal") else 1.0
                         for c, p in enumerate(names)], **dt)                             # scale or median
    b = torch.as_tensor([spec[p][2] if kind[c] == "lognormal" else 1.0 for c, p in enumerate(names)], **dt)
    free = torch.ones(2 * P, **dt)
    free[[P + c for c in given]] = 0
    cols = [k for k in range(2 * P) if free[k] > 0]

    # the paper's range prior for some components ("range"), normal on the z scale for the others
    family = POPULATIONS[population]
    rc = [c for c, p in enumerate(names) if family[p] == "range"]
    (m_lo, m_hi), (t_lo, t_hi) = RANGE_HYPER["mu"], RANGE_HYPER["tau"]
    if rc:
        if sampler != "rw":
            raise ValueError("the 'range' population needs sampler='rw': its support depends on mu")
        if any(names[c] in (tau_prior or {}) for c in rc):
            raise ValueError("the 'range' population takes no tau_prior: tau ~ U(RANGE_HYPER['tau'])")
        if PHYS_RANGE[0] > m_lo:
            raise ValueError(f"PHYS_RANGE {PHYS_RANGE} does not cover the lower end of mu, {m_lo}")
    is_rng = torch.zeros(P, dtype=torch.bool, device=device)
    if rc:
        is_rng[rc] = True
    lo, hi = PHYS_RANGE
    log_ratio, w = _log_ratio_fn(zp, lp1, rc)

    def unpack(u):  # u: (rows, 2P) -> mu, tau; (mu, log tau) for normal components, logits for range ones
        mu, tau = u[:, :P], torch.exp(u[:, P:])
        if rc:
            mu = torch.where(is_rng, m_lo + (m_hi - m_lo) * torch.sigmoid(u[:, :P]), mu)
            tau = torch.where(is_rng, t_lo + (t_hi - t_lo) * torch.sigmoid(u[:, P:]), tau)
        return mu, tau

    def log_post(u):  # u: (chains, 2P)
        mu, tau = unpack(u)
        loglik = (torch.logsumexp(log_ratio(mu, tau), -1) - math.log(S)).sum(-1)
        # tau priors on the log scale: half-normal (with the Jacobian), log-normal, or nothing if given
        lp_tau = torch.where(is_half, -0.5 * (tau / a) ** 2 + u[:, P:],
                             torch.where(is_logn, -0.5 * ((u[:, P:] - torch.log(a)) / b) ** 2, torch.zeros_like(tau)))
        lp_mu = -0.5 * ((mu - m0) / s0) ** 2
        if rc:  # uniform mu and tau: the Jacobians of their logit coordinates (constants dropped)
            lp_mu = torch.where(is_rng, _log_logistic(u[:, :P]), lp_mu)
            lp_tau = torch.where(is_rng, _log_logistic(u[:, P:]), lp_tau)
        return loglik + lp_mu.sum(-1) + lp_tau.sum(-1)

    def proposal_cov(h):  # h: (T, chains, 2P); scaled covariance around each group's mean (Haario et al.)
        means = torch.zeros(M, 2 * P, **dt).index_add_(0, gidx, h.mean(0)) / (n_chains // M)
        return (torch.cov((h - means[gidx]).reshape(-1, 2 * P).T) * 2.38 ** 2 / len(cols)
                + 1e-8 * torch.eye(2 * P, **dt))

    def run(u, lp, cov, n_iter, thin=1, adapt=False):
        """n_iter random-walk Metropolis steps from u. Adapts cov if ``adapt``, else keeps every thin-th state."""
        L = torch.linalg.cholesky(cov)
        history, kept, accepted = [], [], torch.zeros((), **dt)
        for it in range(n_iter):
            if adapt and it >= 500 and it % 250 == 0:
                cov = proposal_cov(torch.stack(history[-2000:]))
                L = torch.linalg.cholesky(cov)
            prop = u + (torch.randn(u.shape, generator=gen, **dt) @ L.T) * free
            lp_prop = log_post(prop)
            acc = torch.log(torch.rand(n_chains, generator=gen, **dt)) < lp_prop - lp
            u = torch.where(acc[:, None], prop, u)
            lp = torch.where(acc, lp_prop, lp)
            accepted += acc.sum()
            if adapt:
                history.append(u.clone())
            elif it % thin == 0:
                kept.append(u.clone())
        psi = torch.stack(kept, 1).cpu().numpy() if kept else None                     # (chains, draws, 2P)
        return u, lp, cov, psi, accepted.item() / (n_chains * n_iter)

    def value_and_grad(u):  # log_post and its gradient with respect to the free coordinates
        with torch.enable_grad():
            v = u.detach().requires_grad_(True)
            lp = log_post(v)
            (g,) = torch.autograd.grad(lp.sum(), v)
        return lp.detach(), torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * free

    def hmc_metric(h):
        """The inverse mass matrix of every chain, from the draws of its group (h: (T, chains, 2P)), with Stan's
        regularization, and its Cholesky factor. Without draws, 0.01 times the identity."""
        if h is None:
            m = 0.01 * torch.eye(2 * P, **dt).expand(M, -1, -1)
        else:
            m = torch.stack([torch.cov(h[:, gidx == k].reshape(-1, 2 * P).T) for k in range(M)])
            n = h.shape[0] * (n_chains // M)
            m = n / (n + 5) * m + 1e-3 * 5 / (n + 5) * torch.eye(2 * P, **dt)
        m = (m * torch.outer(free, free) + torch.diag(1 - free))[gidx]                      # given taus stay put
        return m, torch.linalg.cholesky(m)

    def hmc(u, lp, g, eps, minv, lm, n_iter, n_leap, thin=1, adapt=False, delta=0.8):
        """n_iter HMC transitions of n_leap leapfrog steps, with step sizes eps per chain. With ``adapt``, the step
        sizes are tuned by dual averaging (Hoffman & Gelman 2014) and every state is returned (a list);
        otherwise the step sizes are jittered by ±20% and every thin-th state is returned (chains, draws, 2P)."""
        velocity = lambda p: torch.einsum("cij,cj->ci", minv, p)
        kept, accepted, divergent = [], torch.zeros((), **dt), torch.zeros((), **dt)
        if adapt:
            mu_da, H, log_bar = torch.log(10 * eps), torch.zeros_like(eps), torch.zeros_like(eps)
        for it in range(n_iter):
            e = torch.randn(u.shape, generator=gen, **dt) * free
            p = torch.linalg.solve_triangular(lm.transpose(-1, -2), e.unsqueeze(-1), upper=True).squeeze(-1)
            step = eps if adapt else eps * (0.8 + 0.4 * torch.rand(n_chains, generator=gen, **dt))
            un, pn = u, p + 0.5 * step[:, None] * g
            for leap in range(n_leap):
                un = un + step[:, None] * velocity(pn)
                lpn, gn = value_and_grad(un)
                pn = pn + (step if leap < n_leap - 1 else 0.5 * step)[:, None] * gn
            log_a = torch.nan_to_num(lpn - 0.5 * (pn * velocity(pn)).sum(-1) - lp + 0.5 * (e ** 2).sum(-1),
                                     nan=-math.inf)
            acc = torch.log(torch.rand(n_chains, generator=gen, **dt)) < log_a
            u, lp, g = torch.where(acc[:, None], un, u), torch.where(acc, lpn, lp), torch.where(acc[:, None], gn, g)
            accepted += acc.sum()
            divergent += (log_a < -1000).sum()
            if adapt:
                t = it + 1
                H = (1 - 1 / (t + 10)) * H + (delta - torch.exp(torch.clamp(log_a, max=0))) / (t + 10)
                log_eps = mu_da - math.sqrt(t) / 0.05 * H
                log_bar = t ** -0.75 * log_eps + (1 - t ** -0.75) * log_bar
                eps = torch.exp(log_eps)
                kept.append(u.clone())
            elif it % thin == 0:
                kept.append(u.clone())
        out = kept if adapt else torch.stack(kept, 1).cpu().numpy()
        return (u, lp, g, torch.exp(log_bar) if adapt else eps, out, accepted.item() / (n_chains * n_iter),
                int(divergent.item()))

    # start from the stage-1 draw means with a moderate spread; given taus at their values
    zbar = zp.mean(1)
    u = torch.cat([zbar.mean(0), torch.log(zbar.std(0) + 0.05)])[None].repeat(n_chains, 1)
    logit = lambda q: math.log(q) - math.log1p(-q)
    for c in rc:  # range components: mu below nearly every draw (the support is x >= mu), tau near its lower end
        x05 = torch.quantile(w[..., c], 0.05, dim=1).min().item()
        mu0 = min(max(x05, m_lo + 0.01), m_hi - 0.01)
        u[:, c] = logit((mu0 - m_lo) / (m_hi - m_lo))
        u[:, P + c] = logit((1.1 - t_lo) / (t_hi - t_lo))
    u = u + 0.1 * torch.randn(u.shape, generator=gen, **dt) * free
    for c, v in given.items():
        u[:, P + c] = torch.as_tensor(np.log(np.broadcast_to(v, (M,)))[group], **dt)
    for _ in range(20 if rc else 0):  # a chain that starts outside the support: move its mu halfway to m_lo
        bad = ~torch.isfinite(log_post(u))
        if not bad.any():
            break
        mu_now, _ = unpack(u)
        for c in rc:
            u[bad, c] = torch.logit(0.5 * (mu_now[bad, c] - m_lo) / (m_hi - m_lo))
    divergences = 0
    if sampler == "rw":
        lp = log_post(u)
        u, lp, cov, _, _ = run(u, lp, torch.eye(2 * P, **dt) * 0.01, warmup, adapt=True)
        block, total, first = iterations - warmup, warmup, warmup
    elif sampler == "hmc":
        opts = dict(HMC_DEFAULTS, **(hmc_options or {}))
        n_leap, thin, max_iterations, delta = opts["n_leap"], 1, opts["max_iterations"], opts["delta"]
        lp, g = value_and_grad(u)
        minv, lm = hmc_metric(None)
        eps = torch.full((n_chains,), 0.1, **dt)
        # Stan's warm-up: step size alone, then windows that also estimate the metric, then step size alone
        for length, update in [(75, False), (25, True), (50, True), (100, True), (200, True), (50, False)]:
            u, lp, g, eps, hist, _, _ = hmc(u, lp, g, eps, minv, lm, length, n_leap, adapt=True, delta=delta)
            if update:
                minv, lm = hmc_metric(torch.stack(hist))
        block, total, first = opts["iterations"], 500, 500
    else:
        raise ValueError(f"unknown sampler {sampler!r}")
    per_chain = -(-block // thin)                                                           # draws kept per chain
    while True:
        if sampler == "rw":
            u, lp, _, psi, acceptance = run(u, lp, cov, block, thin=max(1, block // per_chain))
        else:
            u, lp, g, _, psi, acceptance, div = hmc(u, lp, g, eps, minv, lm, block, n_leap,
                                                    thin=max(1, block // per_chain))
            divergences += div
        total += block
        rhat, ess_bulk, ess_tail = _diagnostics(psi, group, cols)
        converged = bool((rhat <= rhat_max).all() and min(ess_bulk.min(), ess_tail.min()) >= ess_min)
        if converged or total + (total - first) > max_iterations:
            break
        if sampler == "rw":
            cov = proposal_cov(torch.as_tensor(psi, **dt).transpose(0, 1))                # re-adapt from this block
        else:
            minv, lm = hmc_metric(torch.as_tensor(psi, **dt).transpose(0, 1))
            u, lp, g, eps, _, _, _ = hmc(u, lp, g, eps, minv, lm, 50, n_leap, adapt=True, delta=delta)
            total += 50
        block = total - first
    keys = [f"mu_{p}" for p in names] + [f"tau_{p}" for p in names]
    full = lambda x, fill: dict(zip(keys, [float(x[cols.index(k)]) if k in cols else fill for k in range(2 * P)]))
    flat = psi.reshape(-1, 2 * P)
    mu, tau = unpack(torch.as_tensor(flat, **dt))
    # individuals: resample the stage-1 draws with weights p_hier(z | psi) / p1'(z), one draw per psi draw
    idx = np.empty((flat.shape[0], N), dtype=np.int64)
    ess = np.zeros(N)
    step = max(1, int(2e7 // (N * S)))
    for b in range(0, flat.shape[0], step):
        w = torch.softmax(log_ratio(mu[b:b + step], tau[b:b + step]), -1)                   # (B, N, S)
        ess += (1 / (w ** 2).sum(-1)).sum(0).cpu().numpy()
        idx[b:b + step] = torch.multinomial(w.reshape(-1, S), 1, generator=gen).reshape(w.shape[0], N).cpu().numpy()
    z = draws[np.arange(N)[None, :], idx]                                                  # (draws, N, 9)
    if rc:  # psi on each component's own scale: natural for the range components
        mu_np, tau_np = mu.cpu().numpy(), tau.cpu().numpy()
        psi_out = {f"mu_{p}": mu_np[:, k] for k, p in enumerate(names)} | {f"tau_{p}": tau_np[:, k]
                                                                           for k, p in enumerate(names)}
    else:
        psi_out = ({f"mu_{p}": flat[:, k] for k, p in enumerate(names)}
                   | {f"tau_{p}": np.exp(flat[:, P + k]) for k, p in enumerate(names)})
    from scipy.special import erfc
    mass_above = {names[c]: float(np.max(erfc((hi - psi_out[f"mu_{names[c]}"])
                                              / (psi_out[f"tau_{names[c]}"] * math.sqrt(2))))) for c in rc}
    return {
        "psi": psi_out,
        "population": population,
        "support_mass_above": mass_above,
        "z": z,
        "rhat": full(rhat, 1.0),
        "ess_bulk": full(ess_bulk, np.nan),
        "ess_tail": full(ess_tail, np.nan),
        "converged": converged,
        "iterations": total,
        "sampler": sampler,
        "divergences": divergences,
        "acceptance": acceptance,
        "ess_per_individual": ess / flat.shape[0],
    }


def fit_population(estimator, Y, tP, tI, rounds=3, n_proposals=20_000, n_focused=50_000, n_keep=5_000,
                   seed=0, fallback=None, tau_prior=None, keep_draws=False, stage2=None, log=print,
                   population="logit-normal", keep_rounds=False):
    """The whole amortized fit of a population: stage 1 under p1, then ``rounds``
    rounds of (collapsed stage 2 -> focused stage 1), and a final stage 2.

    ``population`` is passed to ``stage2_collapsed``; only the components with a
    normal population are focused (with "paper", rho_d and alpha_d; R and C keep
    p1). With ``keep_rounds``, the result also holds ``round_posteriors``: per round,
    the psi draws, the stage-2 draws of the pooled components (z scale, float32) and
    the effective number of stage-1 draws per individual.

    ``Y``: (N, n) data on the device. ``fallback(i)``, if given, returns n_keep
    exact draws of z under p1 (e.g. from NUTS) for an individual whose k-hat stays
    above 0.7 in the first stage 1; the focused rounds apply no fallback and only
    log their largest k-hat. Returns the final stage-2 result with the
    stage-1 diagnostics and one summary row per round. ``tau_prior`` is passed to
    ``stage2_collapsed``, and so are the options in ``stage2`` (e.g. ``{"sampler": "hmc"}``). With ``keep_draws``, the result also holds the final
    stage-1 draws (``draws``) and their prior (``prior``), for running stage 2 again.
    """

    g = torch.Generator(device=Y.device).manual_seed(seed)
    nrng = np.random.default_rng(seed)
    names = list(POOLED)
    N = Y.shape[0]
    start = time.time()
    res = [stage1(estimator, Y[i], tP, tI, n_proposals=n_proposals, n_keep=n_keep, rng=nrng, generator=g)
           for i in range(N)]
    draws, prior = np.stack([r["draws"].cpu().numpy() for r in res]), None
    stage1_info = dict(khat=np.array([r["khat"] for r in res]), ess=np.array([r["ess"] for r in res]),
                       proposal=[r["proposal"] for r in res])
    for i in np.where(stage1_info["khat"] > 0.7)[0] if fallback is not None else []:
        draws[i] = fallback(i)
        stage1_info["proposal"][i] = "NUTS"
        log(f"individual {i + 1}: k-hat {stage1_info['khat'][i]:.2f}, replaced by NUTS draws")
    stage1_info["zRC"] = draws[:, :, :2].astype(np.float32)  # the no-pooling posteriors of R and C (z scale)
    summary = [dict(round=0, stage1_s=time.time() - start, khat_max=stage1_info["khat"].max())]
    log(f"stage 1 under p1: {summary[0]['stage1_s']:.0f} s, max k-hat {summary[0]['khat_max']:.2f}")
    focus = np.array([POPULATIONS[population][p] == "normal" for p in names])
    round_posteriors = []
    for k in range(rounds + 1):
        t = time.time()
        post = stage2_collapsed(draws, prior=prior, seed=seed + k, device=str(Y.device), tau_prior=tau_prior,
                                population=population, **(stage2 or {}))
        summary[-1].update(stage2_s=time.time() - t, rhat_max=max(post["rhat"].values()),
                           ess_min=np.nanmin(list(post["ess_bulk"].values()) + list(post["ess_tail"].values())),
                           stage2_iterations=post["iterations"], converged=post["converged"],
                           ess_individual_median=np.median(post["ess_per_individual"]),
                           ess_individual_min=np.min(post["ess_per_individual"]),
                           **{k2: np.median(v) for k2, v in post["psi"].items()})
        log(f"round {k}: stage 2 {summary[-1]['stage2_s']:.0f} s, {post['iterations']} iterations"
            + ("" if post["converged"] else " (not converged)")
            + f", max R-hat {summary[-1]['rhat_max']:.3f}, min ESS {summary[-1]['ess_min']:.0f}, "
            + ", ".join(f"{p} {summary[-1][p]:.3f}" for p in ["tau_R", "tau_C", "tau_rho_d", "tau_alpha_d"])
            + f"; stage-1 draws per individual: median {summary[-1]['ess_individual_median']:.0f}, "
            + f"min {summary[-1]['ess_individual_min']:.0f}")
        if keep_rounds:
            round_posteriors.append(dict(round=k, psi=post["psi"], ess_per_individual=post["ess_per_individual"],
                                         zp=post["z"][:, :, POOLED_IDX].astype(np.float32)))
        if k == rounds or not focus.any():
            break
        center = np.array([post["psi"][f"mu_{p}"].mean() if f else np.nan for p, f in zip(names, focus)])
        scale = 2 * np.array([np.quantile(post["psi"][f"tau_{p}"], 0.975) if f else np.nan
                              for p, f in zip(names, focus)])
        new = FocusedPrior(center, scale, focused=None if focus.all() else focus)
        old_lp = (log_prior_components(torch.as_tensor(draws)).numpy()[:, :, POOLED_IDX].sum(-1) if prior is None
                  else prior.pooled_log_prob(draws).sum(-1))
        lw = new.pooled_log_prob(draws).sum(-1) - old_lp
        t = time.time()
        res = []
        for i in range(N):
            w = np.exp(lw[i] - lw[i].max())
            w /= w.sum()
            res.append(stage1(estimator, Y[i], tP, tI, n_proposals=n_focused, n_keep=n_keep, rng=nrng, generator=g,
                              prior=new, init=draws[i][nrng.choice(w.size, size=2000, p=w)], rounds=3))
        draws, prior = np.stack([r["draws"].cpu().numpy() for r in res]), new
        summary.append(dict(round=k + 1, stage1_s=time.time() - t, khat_max=max(r["khat"] for r in res)))
        log(f"  focused stage 1: {summary[-1]['stage1_s']:.0f} s, max k-hat {summary[-1]['khat_max']:.2f}")
    post["stage1"] = stage1_info
    post["rounds"] = summary
    if keep_rounds:
        post["round_posteriors"] = round_posteriors
    if keep_draws:
        post["draws"], post["prior"] = draws, prior
    post["seconds"] = time.time() - start
    return post


# --------------------------------------------------------------------------- stage 2: two-stage Gibbs

def stage2(draws: np.ndarray, iterations=4000, thin=2, mh_steps=10, seed=0, prior=None):
    """Gibbs sampler for the hierarchical model from stage-1 draws.

    ``draws``: (N, S, 9) stage-1 draws of z for N individuals under the stage-1
    prior (p1, or a ``FocusedPrior`` passed as ``prior``). The pooled components
    get a normal population distribution on the z scale; the others keep p1, so
    they cancel. Individual parameters are updated by independence
    Metropolis-Hastings, proposing among each individual's stage-1 draws (Lunn et
    al. 2013), so the likelihood is never evaluated.
    """

    rng = np.random.default_rng(seed)
    N, S, _ = draws.shape
    names = list(POOLED)
    zp = draws[:, :, POOLED_IDX]                                               # (N, S, P)
    if prior is None:                                                          # stage-1 prior of the pooled parts
        lp1 = log_prior_components(torch.as_tensor(draws)).numpy()[:, :, POOLED_IDX]
    else:
        lp1 = prior.pooled_log_prob(draws)
    cur = rng.integers(S, size=N)                                             # current draw of every individual
    mu = zp[np.arange(N), cur].mean(0)
    tau = np.full(len(names), 0.5)
    m0 = np.array([POOLED[p][0] for p in names]); s0 = np.array([POOLED[p][1] for p in names])
    t0 = np.array([POOLED[p][2] for p in names])
    step = np.full(len(names), 0.3)
    keep_psi, keep_idx, accepted = [], [], 0

    def log_ratio(i_draw):  # log p_hier(z | psi) - log p1(z) of the pooled parts, per individual
        z = zp[np.arange(N), i_draw]
        return (-0.5 * ((z - mu) / tau) ** 2 - np.log(tau) - lp1[np.arange(N), i_draw]).sum(-1)

    for it in range(iterations):
        # individuals: independence MH among their stage-1 draws
        cur_lr = log_ratio(cur)
        for _ in range(mh_steps):
            prop = rng.integers(S, size=N)
            prop_lr = log_ratio(prop)
            acc = np.log(rng.random(N)) < prop_lr - cur_lr
            cur = np.where(acc, prop, cur)
            cur_lr = np.where(acc, prop_lr, cur_lr)
            accepted += acc.sum()
        z = zp[np.arange(N), cur]                                             # (N, P)
        # population locations: conjugate normal
        prec = 1 / s0 ** 2 + N / tau ** 2
        mean_ = (m0 / s0 ** 2 + z.sum(0) / tau ** 2) / prec
        mu = mean_ + rng.standard_normal(len(names)) / np.sqrt(prec)
        # population scales: random-walk MH on log tau, prior half-normal(0, t0)
        def log_post_tau(t):
            return -N * np.log(t) - 0.5 * ((z - mu) ** 2).sum(0) / t ** 2 - 0.5 * (t / t0) ** 2 + np.log(t)
        prop_t = tau * np.exp(step * rng.standard_normal(len(names)))
        acc_t = np.log(rng.random(len(names))) < log_post_tau(prop_t) - log_post_tau(tau)
        tau = np.where(acc_t, prop_t, tau)
        if it < iterations // 4:  # adapt the tau step during burn-in
            step *= np.where(acc_t, 1.02, 0.99)
        if it >= iterations // 4 and it % thin == 0:
            keep_psi.append(np.concatenate([mu, tau]))
            keep_idx.append(cur.copy())
    psi = np.array(keep_psi)
    idx = np.array(keep_idx)                                                  # (draws, N)
    theta_z = draws[np.arange(N)[None, :], idx]                               # (draws, N, 9)
    return {
        "psi": {f"mu_{p}": psi[:, k] for k, p in enumerate(names)} | {f"tau_{p}": psi[:, len(names) + k] for k, p in enumerate(names)},
        "z": theta_z,
        "acceptance": accepted / (iterations * mh_steps * N),
    }


# --------------------------------------------------------------------------- evaluation helpers

def sample_hierarchical(psi: dict, n: int, tP: torch.Tensor, tI: torch.Tensor, generator: torch.Generator,
                        population="logit-normal"):
    """A population of n individuals from the hierarchical model.

    The pooled components are drawn from their population (``population``, see
    ``POPULATIONS``), using the ``psi`` keys ``mu_<name>`` and ``tau_<name>``: N(mu,
    tau^2) on the z scale, or for the paper's range prior mu + tau |nu| on the natural
    scale, kept only inside PHYS_RANGE. The others come from p1. Rows whose
    covariance fails are redrawn. Returns (z_true, y), each with n rows.
    """

    family = POPULATIONS[population]
    lo, hi = PHYS_RANGE
    zs, ys, kept = [], [], 0
    while kept < n:
        m = 2 * (n - kept) + 10
        z = sample_prior(m, generator, device=tP.device)
        inside = torch.ones(m, dtype=torch.bool, device=tP.device)
        for c, name in zip(POOLED_IDX, POOLED):
            e = torch.randn(m, generator=generator, device=tP.device, dtype=z.dtype)
            if family[name] == "range":
                x = psi[f"mu_{name}"] + psi[f"tau_{name}"] * e.abs()
                inside &= (x > lo) & (x < hi)
                z[:, c] = torch.logit((x.clamp(lo + 1e-12, hi - 1e-12) - lo) / (hi - lo))
            else:
                z[:, c] = psi[f"mu_{name}"] + psi[f"tau_{name}"] * e
        z, y = simulate(z[inside], tP, tI, generator)
        zs.append(z)
        ys.append(y)
        kept += z.shape[0]
    return torch.cat(zs)[:n], torch.cat(ys)[:n]


def to_physical(zRC: np.ndarray) -> np.ndarray:
    """z scale -> natural scale for R and C (last axis of length 2)."""

    lo, hi = PHYS_RANGE
    return lo + (hi - lo) / (1 + np.exp(-zRC))


def anchor_population(z_phys_anchors: np.ndarray, n_values=8, rng=None, prior=None) -> np.ndarray:
    """The spread of the physical population, learned from K anchor individuals with measured R and C.

    ``z_phys_anchors``: the anchors' physical values on the z scale (K, 2). With
    z ~ N(mu, tau^2) in the population and a flat prior on mu, the anchors give the
    likelihood tau^-(K-1) exp(-(K - 1) s^2 / (2 tau^2)) for tau (s: their sample
    sd), and mu | tau, anchors ~ N(mean(anchors), tau^2 / K). With ``prior=None``
    the prior on tau is p(tau) ∝ 1/tau, so that tau^2 | anchors ~ Inv-chi^2(K - 1, s^2)
    (Gelman et al., BDA3, §3.2). ``prior=("lognormal", median, sd)`` instead uses a
    log-normal prior on tau, for example from physiological knowledge, which guards
    against anchors that happen to be close together; the posterior is then
    computed on a grid. Returns ``n_values`` stratified draws of (tau_R, tau_C),
    shape (n_values, 2): the quantiles at (i + 1/2) / n_values, paired between R
    and C at random. They are meant for the ``("cut", values)`` tau prior of
    ``stage2_collapsed``, so that the spread comes from the anchors (and the prior)
    alone and not from the low-fidelity likelihood; ``anchor_correct`` then uses the
    same draws.
    """

    from scipy.stats import chi2

    rng = rng or np.random.default_rng()
    K = z_phys_anchors.shape[0]
    s = z_phys_anchors.std(0, ddof=1)
    q = (np.arange(n_values) + 0.5) / n_values
    if prior is None:
        tau = s[None] * np.sqrt((K - 1) / chi2.ppf(1 - q, K - 1))[:, None]                 # (n_values, 2), increasing
    else:
        kind, median, sd = prior
        if kind != "lognormal":
            raise ValueError(f"unknown prior {kind!r}")
        log_t = np.linspace(math.log(1e-3), math.log(10.0), 20_001)
        tau = np.empty((n_values, 2))
        for c in range(2):
            lp = (-0.5 * ((log_t - math.log(median)) / sd) ** 2                             # prior density of log tau
                  - (K - 1) * log_t - (K - 1) * s[c] ** 2 / (2 * np.exp(2 * log_t)))        # anchors' likelihood
            w = np.exp(lp - lp.max())
            cdf = np.cumsum(w) / w.sum()
            tau[:, c] = np.exp(np.interp(q, cdf, log_t))
    tau[:, 1] = rng.permutation(tau[:, 1])
    return tau


def anchor_correct(zRC: np.ndarray, mu: np.ndarray, z_phys_anchors: np.ndarray, rng: np.random.Generator,
                   tau: np.ndarray | None = None):
    """Remove a population bias learned from anchor individuals with measured R and C.

    ``zRC``: stage-2 draws of R and C on the z scale (draws, N, 2); ``mu``: the
    matching draws of mu_R and mu_C (draws, 2); ``z_phys_anchors``: the anchors'
    physical values on the z scale (K, 2). The anchors are K draws from the
    physical population, so for every draw the bias is b = mu - mu_phys with
    mu_phys ~ N(mean(anchors), tau^2 / K); the corrected draws are zRC - b.
    ``tau``: the matching draws of tau_R and tau_C (draws, 2) when the fit took the
    spread from the anchors (``anchor_population``); otherwise the anchors' sample
    sd is used.
    """

    K = z_phys_anchors.shape[0]
    s = z_phys_anchors.std(0, ddof=1) if tau is None else tau
    bias = mu - z_phys_anchors.mean(0) + rng.standard_normal(mu.shape) * s / math.sqrt(K)
    return zRC - bias[:, None, :]


def nuts_reference(model_name: str, data: dict, path, params=("R", "C", "rho_d", "alpha_d"), chains=4, warmup=1000,
                   sampling=1000, seed=7, adapt_delta=0.95, max_treedepth=12) -> dict:
    """NUTS on a model in stan/amortized/ (e.g. the hierarchical reference of stage 2).

    Returns, and saves to ``path`` (npz), the draws of ``params`` (draws x
    individuals) and of the population parameters ``mu_<name>``, ``tau_<name>``, the
    wall time, the number of divergent transitions, and the largest rank-normalized
    R-hat and smallest bulk and tail ESS over all of these, as in ``stage2_collapsed``.
    """

    model = stan_model(model_name)
    start = time.time()
    fit = model.sample(data=data, chains=chains, parallel_chains=chains, iter_warmup=warmup, iter_sampling=sampling,
                       seed=seed, inits=0.5, adapt_delta=adapt_delta, max_treedepth=max_treedepth,
                       show_progress=False)
    wall = time.time() - start
    psi_names = [f"{a}_{p}" for p in POOLED for a in ("mu", "tau")]
    out = {name: fit.stan_variable(name).astype(np.float32) for name in list(params) + psi_names}
    raw = fit.draws(concat_chains=False)                                                   # (draws, chains, columns)
    wanted = set(params) | set(psi_names)
    picked = [k for k, c in enumerate(fit.column_names) if c.split("[")[0] in wanted]
    rhat, bulk, tail = _diagnostics(np.transpose(raw[:, :, picked], (1, 0, 2)).astype(float),
                                    np.zeros(chains, dtype=int), list(range(len(picked))))
    out |= dict(wall=wall, divergences=int(fit.divergences.sum()), max_rhat=float(rhat.max()),
                min_ess=float(bulk.min()), min_ess_tail=float(tail.min()), chains=chains, warmup=warmup,
                sampling=sampling, seed=seed, adapt_delta=adapt_delta)
    np.savez(path, **out)
    return out


def save_estimator(estimator, path):
    torch.save({"state": estimator.state_dict(), "config": estimator.config}, path)


def load_estimator(path, device):
    """Load a saved flow and set PHYS_RANGE to the range it was trained on (LEGACY_RANGE for flows saved before
    the range was recorded), so that processes that only load the flow use the right range."""

    saved = torch.load(path, map_location=device)
    config = dict(saved["config"])
    config.setdefault("phys_range", LEGACY_RANGE)
    n_features = saved["state"]["f_shift"].numel()
    est = Estimator(torch.zeros(n_features), torch.ones(n_features), torch.zeros(9), torch.ones(9), **config)
    est.load_state_dict(saved["state"])
    set_phys_range(*config["phys_range"])
    return est.to(device).eval()


def population_job(spec: dict) -> dict:
    """One ``fit_population`` run, for ``run_jobs``.

    ``spec`` keys: ``estimator`` (path), ``device``, ``tP`` and ``tI`` (arrays), and
    either ``Y`` (data array, N x n) or ``psi`` and ``n`` (simulate a population from
    the hierarchical model with ``sim_seed``), plus optional ``fit`` (keyword
    arguments of ``fit_population``), ``label`` and ``save_draws`` (a path: the final
    stage-1 draws and their focused prior are saved there). ``stage2_variants`` maps
    names to keyword arguments of ``stage2_collapsed`` (for example other tau priors):
    stage 2 is run again on the final stage-1 draws for each, so that stage 1 is
    shared, and ``keep`` (default 4000) of each variant's draws are returned under
    ``variants``. Returns numpy results only.
    """

    device = spec["device"]
    est = load_estimator(spec["estimator"], device)
    tP = torch.as_tensor(spec["tP"], device=device, dtype=torch.float64)
    tI = torch.as_tensor(spec["tI"], device=device, dtype=torch.float64)
    z_true = None
    if "Y" in spec:
        Y = torch.as_tensor(spec["Y"], device=device, dtype=torch.float64)
    else:
        g = torch.Generator(device=device).manual_seed(spec["sim_seed"])
        z, Y = sample_hierarchical(spec["psi"], spec["n"], tP, tI, g,
                                   population=spec.get("fit", {}).get("population", "logit-normal"))
        z_true = z.cpu().numpy()
    variants = spec.get("stage2_variants", {})
    post = fit_population(est, Y, tP, tI, log=lambda s: None, keep_draws="save_draws" in spec or bool(variants),
                          **spec.get("fit", {}))
    if "save_draws" in spec:
        prior = post["prior"]
        np.savez(spec["save_draws"], draws=post["draws"].astype(np.float32),
                 center=np.array([]) if prior is None else prior.center,
                 scale=np.array([]) if prior is None else prior.scale,
                 focused=np.array([]) if prior is None else prior.focused,
                 z_true=np.array([]) if z_true is None else z_true)
    return {
        "label": spec.get("label"),
        "psi": post["psi"],
        "zRC": post["z"][:, :, :2].astype(np.float32),
        "z_true": z_true,
        "stage1_zRC": post["stage1"]["zRC"],
        "khat": post["stage1"]["khat"],
        "proposal": post["stage1"]["proposal"],
        "rhat": post["rhat"],
        "ess_min": post["rounds"][-1]["ess_min"],
        "converged": post["converged"],
        "stage2_iterations": post["iterations"],
        "rounds": post["rounds"],
        "ess_per_individual": post["ess_per_individual"],
        "seconds": post["seconds"],
        "variants": {name: _stage2_variant(post, kw, device, spec.get("keep", 4000)) for name, kw in variants.items()},
    }


def _stage2_variant(post, kw, device, keep):
    """Stage 2 again on the final stage-1 draws of ``post``, with ``keep`` of its draws (numpy only)."""
    start = time.time()
    r = stage2_collapsed(post["draws"], prior=post["prior"], device=device,
                         **(dict(population=post.get("population", "logit-normal")) | kw))
    n = r["z"].shape[0]
    idx = np.random.default_rng(0).choice(n, size=min(keep, n), replace=False)
    return {"psi": {k: v[idx] for k, v in r["psi"].items()}, "zRC": r["z"][idx, :, :2].astype(np.float32),
            "rhat": r["rhat"], "ess_min": min(np.nanmin(list(r["ess_bulk"].values())), np.nanmin(list(r["ess_tail"].values()))),
            "converged": r["converged"], "iterations": r["iterations"], "divergences": r["divergences"],
            "seconds": time.time() - start}


def _run_list(specs):
    return [population_job(s) for s in specs]


def run_jobs(specs: list, devices: list) -> list:
    """Run ``population_job`` for every spec, one process per device (one job per GPU at a time).

    Jobs are assigned longest first to the least-loaded device, using the optional
    ``cost`` key of each spec (default: the number of individuals).
    """

    import concurrent.futures
    import multiprocessing

    groups = {d: [] for d in devices}
    load = {d: 0.0 for d in devices}
    cost = lambda s: s.get("cost", len(s["Y"]) if "Y" in s else s["n"])
    for k in sorted(range(len(specs)), key=lambda k: -cost(specs[k])):
        d = min(devices, key=lambda dd: load[dd])
        groups[d].append((k, dict(specs[k], device=d)))
        load[d] += cost(specs[k])
    results = [None] * len(specs)
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices), mp_context=ctx) as pool:
        futures = {pool.submit(_run_list, [s for _, s in group]): [k for k, _ in group]
                   for d, group in groups.items() if group}
        for fut, ks in futures.items():
            for k, r in zip(ks, fut.result()):
                results[k] = r
    return results
