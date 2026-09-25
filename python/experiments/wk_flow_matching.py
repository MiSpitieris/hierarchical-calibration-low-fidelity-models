"""Flow matching posterior estimation (FMPE) for the WK2 PI-GP with discrepancy.

An alternative to the neural spline flow of ``wk_amortized.Estimator``, following
the flow matching posterior estimation of Dax, Wildberger et al. (NeurIPS 2023).
A network v(x, t, y) is trained by regression on straight paths from N(0, I) at
t = 0 to the standardized parameters z at t = 1, and samples come from solving
dx/dt = v from t = 0 to t = 1.

``FMEstimator`` has the interface that ``wk_amortized.stage1`` uses
(``sample_and_log_prob`` and ``log_prob``), so it can replace the spline flow
directly. Its log density needs the divergence of v integrated along the ODE path
(exactly: one forward-mode derivative per parameter at every evaluation), which
costs far more than the spline flow's single pass. ``KernelProposal`` avoids this
for any estimator: it draws samples for one data set and turns them into a
mixture of Student-t kernels, whose density is exact and cheap.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from wk_amortized import data_features

_LOG_2PI = math.log(2 * math.pi)


class _Block(torch.nn.Module):
    """A residual block whose update is gated by the conditioning (time and data)."""

    def __init__(self, width, cond):
        super().__init__()
        self.lin1, self.lin2 = torch.nn.Linear(width, width), torch.nn.Linear(width, width)
        self.gate = torch.nn.Linear(cond, width)

    def forward(self, h, c):
        return h + self.lin2(F.silu(self.lin1(F.silu(h)))) * torch.sigmoid(self.gate(c))


class FMEstimator(torch.nn.Module):
    """q(z | y) from flow matching: the same data embedding as ``wk_amortized.Estimator``
    and a residual network for the vector field.

    Training samples t from p(t) ∝ t^(1 / (1 + alpha)), which puts more weight near
    the posterior end, and uses the paths x_t = (1 - (1 - sigma_min) t) x_0 + t x_1.
    Sampling and densities use ``steps`` steps of the classical Runge-Kutta method.
    """

    def __init__(self, f_shift, f_scale, z_shift, z_scale, embed=64, width=256, blocks=5, frequencies=8,
                 sigma_min=1e-4, alpha=1.0, steps=16):
        super().__init__()
        self.config = dict(embed=embed, width=width, blocks=blocks, frequencies=frequencies,
                           sigma_min=sigma_min, alpha=alpha, steps=steps)
        for name, v in dict(f_shift=f_shift, f_scale=f_scale, z_shift=z_shift, z_scale=z_scale).items():
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32))
        self.register_buffer("freq", math.pi * torch.arange(1, frequencies + 1, dtype=torch.float32))
        n, d = self.f_shift.numel(), self.z_shift.numel()
        self.embed = torch.nn.Sequential(torch.nn.Linear(n, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256),
                                         torch.nn.SiLU(), torch.nn.Linear(256, embed))
        cond = embed + 1 + 2 * frequencies
        self.inp = torch.nn.Linear(d + cond, width)
        self.blocks = torch.nn.ModuleList([_Block(width, cond) for _ in range(blocks)])
        self.out = torch.nn.Linear(width, d)

    @classmethod
    def from_simulations(cls, z, y, **kwargs):
        """Build an estimator whose standardization comes from simulated (z, y)."""
        f = data_features(y.float())
        return cls(f.mean(0), f.std(0), z.float().mean(0), z.float().std(0), **kwargs)

    def _context(self, y):
        return self.embed((data_features(y.float()) - self.f_shift) / self.f_scale)

    def velocity(self, x, t, c):
        """v(x, t, y) on the standardized scale; x: (B, 9), t: (B,), c: data embedding (B, embed)."""
        a = t[:, None] * self.freq
        cond = torch.cat([t[:, None], torch.sin(a), torch.cos(a), c], -1)
        h = self.inp(torch.cat([x, cond], -1))
        for block in self.blocks:
            h = block(h, cond)
        return self.out(F.silu(h))

    def loss(self, z, y, generator=None):
        """The flow matching loss for a batch of simulated pairs (z, y)."""
        x1 = (z.float() - self.z_shift) / self.z_scale
        a = 1 / (1 + self.config["alpha"])
        t = torch.rand(x1.shape[0], device=x1.device, generator=generator) ** (1 / (1 + a))  # p(t) ∝ t^a
        x0 = torch.randn(x1.shape, device=x1.device, generator=generator)
        s = self.config["sigma_min"]
        xt = (1 - (1 - s) * t)[:, None] * x0 + t[:, None] * x1
        return ((self.velocity(xt, t, self._context(y)) - (x1 - (1 - s) * x0)) ** 2).sum(-1).mean()

    def _velocity_div(self, x, t, c):
        """v and its exact divergence, from forward-mode derivatives along each coordinate."""

        def single(xi, ti, ci):
            v = self.velocity(xi[None], ti[None], ci[None])[0]
            return v, v

        jac, v = torch.func.vmap(torch.func.jacfwd(single, has_aux=True))(x, t, c)
        return v, jac.diagonal(dim1=-2, dim2=-1).sum(-1)

    def _solve(self, x, c, t0, t1, divergence):
        """Runge-Kutta from t0 to t1; with ``divergence``, also the integral of div v along the path."""
        steps = self.config["steps"]
        h = (t1 - t0) / steps
        integral = torch.zeros(x.shape[0], device=x.device)
        if divergence:
            f = lambda xx, tt: self._velocity_div(xx, tt, c)
        else:
            f = lambda xx, tt: (self.velocity(xx, tt, c), torch.zeros(xx.shape[0], device=xx.device))
        at = lambda s: torch.full((x.shape[0],), s, device=x.device)
        for k in range(steps):
            t = t0 + k * h
            v1, d1 = f(x, at(t))
            v2, d2 = f(x + 0.5 * h * v1, at(t + 0.5 * h))
            v3, d3 = f(x + 0.5 * h * v2, at(t + 0.5 * h))
            v4, d4 = f(x + h * v3, at(t + h))
            x = x + h / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
            integral = integral + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        return x, integral

    def _base_log_prob(self, x0):
        return -0.5 * (x0 ** 2).sum(-1) - 0.5 * x0.shape[-1] * _LOG_2PI

    @torch.no_grad()
    def sample(self, y, n, chunk=8192):
        """n draws of z for one data set y (n_obs,), without densities (float64 out)."""
        c = self._context(y.unsqueeze(0))
        out = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x1, _ = self._solve(torch.randn(m, self.z_shift.numel(), device=c.device), c.expand(m, -1), 0.0, 1.0, False)
            out.append(x1)
        return (torch.cat(out) * self.z_scale + self.z_shift).double()

    @torch.no_grad()
    def sample_and_log_prob(self, y, n, chunk=4096):
        """n draws of z for one data set y (n_obs,), with their log q (float64 out)."""
        c = self._context(y.unsqueeze(0))
        zs, lqs = [], []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x0 = torch.randn(m, self.z_shift.numel(), device=c.device)
            x1, integral = self._solve(x0, c.expand(m, -1), 0.0, 1.0, True)
            zs.append(x1)
            lqs.append(self._base_log_prob(x0) - integral)  # log q(x1) = log N(x0) - int_0^1 div v dt
        z = torch.cat(zs) * self.z_scale + self.z_shift
        return z.double(), (torch.cat(lqs) - torch.log(self.z_scale).sum()).double()

    @torch.no_grad()
    def log_prob(self, z, y, chunk=4096):
        """log q(z | y) at given points, by solving the ODE backwards from t = 1 (float64 out)."""
        x1 = (z.float() - self.z_shift) / self.z_scale
        c = self._context(y if y.dim() == 2 else y.unsqueeze(0).expand(x1.shape[0], -1))
        out = []
        for s in range(0, x1.shape[0], chunk):
            x0, integral = self._solve(x1[s:s + chunk], c[s:s + chunk], 1.0, 0.0, True)
            out.append(self._base_log_prob(x0) + integral)  # the backward integral is -int_0^1 div v dt
        return (torch.cat(out) - torch.log(self.z_scale).sum()).double()


def train_fm(estimator, draw, validation, epochs=30, per_epoch=1_000_000, batch=4096, lr=1e-3, patience=6,
             log=print):
    """Flow matching training on fresh simulations every epoch, as ``wk_amortized.train``.

    ``draw(n)`` returns n new simulated pairs (z, y); ``validation`` is a fixed (z, y)
    set whose loss (with fixed noise and times) is used for early stopping. Returns
    the validation losses and the seconds spent simulating and updating.
    """

    z_va, y_va = validation
    opt = torch.optim.AdamW(estimator.parameters(), lr=lr)
    steps_per_epoch = per_epoch // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    best, best_state, bad, history = math.inf, None, 0, []
    seconds = dict(simulation=0.0, updates=0.0)
    device = z_va.device
    for epoch in range(epochs):
        start = time.time()
        z_tr, y_tr = draw(per_epoch)
        z_tr, y_tr = z_tr.float(), y_tr.float()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds["simulation"] += time.time() - start
        start = time.time()
        estimator.train()
        for i in range(steps_per_epoch):
            idx = slice(i * batch, (i + 1) * batch)
            loss = estimator.loss(z_tr[idx], y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(estimator.parameters(), 5.0)
            opt.step()
            sched.step()
        estimator.eval()
        g = torch.Generator(device=device).manual_seed(0)
        with torch.no_grad():
            val = torch.stack([estimator.loss(z_va[s:s + 16384], y_va[s:s + 16384], generator=g)
                               for s in range(0, z_va.shape[0], 16384)]).mean().item()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds["updates"] += time.time() - start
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
    return dict(history=history, seconds=seconds)


def save_fm(estimator, path):
    torch.save({"state": estimator.state_dict(), "config": estimator.config}, path)


def load_fm(path, device):
    saved = torch.load(path, map_location=device)
    n_features, d = saved["state"]["f_shift"].numel(), saved["state"]["z_shift"].numel()
    est = FMEstimator(torch.zeros(n_features), torch.ones(n_features), torch.zeros(d), torch.ones(d), **saved["config"])
    est.load_state_dict(saved["state"])
    return est.to(device).eval()


class KernelProposal:
    """An importance-sampling proposal built from an estimator's draws for one data set.

    ``n_centers`` draws of z come from ``estimator`` (its ``sample`` method if it has
    one, else ``sample_and_log_prob``). The proposal is the equal-weight mixture of
    multivariate Student-t kernels (``df``) centred on them, each with covariance
    equal to the draws' covariance times Silverman's factor squared (or
    ``bandwidth`` squared). Its density is exact and cheap, so the estimator's own
    density is never needed. It has the interface that ``wk_amortized.stage1`` uses;
    the centres are drawn again whenever the data set changes.
    """

    def __init__(self, estimator, n_centers=4000, df=5, bandwidth=None):
        self.estimator, self.n_centers, self.df, self.bandwidth = estimator, n_centers, df, bandwidth
        self._key = None

    def _fit(self, y):
        y = y[0] if y.dim() == 2 else y
        key = y.detach().cpu().numpy().tobytes()
        if key == self._key:
            return
        M = self.n_centers
        with torch.no_grad():
            c = (self.estimator.sample(y, M) if hasattr(self.estimator, "sample")
                 else self.estimator.sample_and_log_prob(y, M)[0]).double()
        d = c.shape[1]
        h = self.bandwidth or (4 / (d + 2)) ** (1 / (d + 4)) * M ** (-1 / (d + 4))
        # scale matrix of the t kernels, chosen so that each kernel's covariance is h^2 times that of the draws
        scale = torch.cov(c.T) * h ** 2 * (self.df - 2) / self.df + 1e-9 * torch.eye(d, device=c.device, dtype=c.dtype)
        self._L = torch.linalg.cholesky(scale)
        self._centers = c
        self._centers_w = torch.linalg.solve_triangular(self._L, c.T, upper=False).T
        df = self.df
        self._const = (math.lgamma((df + d) / 2) - math.lgamma(df / 2) - 0.5 * d * math.log(df * math.pi)
                       - torch.log(torch.diagonal(self._L)).sum() - math.log(M))
        self._key = key

    def _log_pdf(self, z, chunk=8192):
        d, df = z.shape[1], self.df
        zw = torch.linalg.solve_triangular(self._L, z.T.to(self._L.dtype), upper=False).T
        cw, cn = self._centers_w, (self._centers_w ** 2).sum(1)
        out = []
        for s in range(0, zw.shape[0], chunk):
            q = zw[s:s + chunk]
            d2 = ((q ** 2).sum(1)[:, None] + cn[None] - 2 * q @ cw.T).clamp_min(0)                # (chunk, M)
            out.append(torch.logsumexp(-0.5 * (df + d) * torch.log1p(d2 / df), 1))
        return self._const + torch.cat(out)

    def sample(self, y, n):
        self._fit(y)
        d, df = self._centers.shape[1], self.df
        dev, dt = self._centers.device, self._centers.dtype
        idx = torch.randint(self.n_centers, (n,), device=dev)
        eps = torch.randn(n, d, device=dev, dtype=dt)
        chi2 = (torch.randn(n, df, device=dev, dtype=dt) ** 2).sum(1)
        return self._centers[idx] + (eps @ self._L.T) * torch.sqrt(df / chi2)[:, None]

    def sample_and_log_prob(self, y, n):
        z = self.sample(y, n)
        return z, self._log_pdf(z)

    def log_prob(self, z, y):
        self._fit(y)
        return self._log_pdf(z)
