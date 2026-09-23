"""Neural Posterior Estimation (NPE) for amortized WK2 inference.

Trains a single conditional normalizing flow ``q(theta | x)`` over the hard
parameter block, amortized across subjects: once trained, any subject's data
``x = [yP, yI]`` yields posterior samples with a forward pass. The marginalized
mean level ``mu_wk2`` is reattached analytically (conjugacy hybrid).

Requires torch + sbi (the generative core in ``simulator`` does not).
"""

from __future__ import annotations

import numpy as np

from .simulator import AmortizedWK2Spec, recover_mu_wk2, sample_prior, simulate_batch


def _require_torch_sbi():
    try:
        import torch
        from sbi.inference import FMPE, SNPE
        from sbi.utils import BoxUniform
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ImportError(
            "Amortized NPE requires torch and sbi. Install them with "
            "`pip install torch sbi`."
        ) from exc
    return torch, {"npe": SNPE, "fmpe": FMPE}, BoxUniform


def _build_density_estimator(
    method: str,
    spec: AmortizedWK2Spec,
    model: str,
    embedding: str,
    embedding_dim: int,
    embedding_hidden: int,
    embedding_layers: int,
    hidden_features: int,
    num_transforms: int,
):
    """Return a density-estimator argument for the chosen inference method.

    ``method="npe"`` builds a discrete normalizing flow (trained by max-
    likelihood); ``method="fmpe"`` builds a continuous flow-matching vector
    field (trained by regression, sampled by integrating an ODE). With
    ``embedding="mlp"`` a learned ``FCEmbedding`` summarizes the raw
    ``n_obs``-vector first, which materially improves the noise-scale posteriors.
    """

    if embedding == "none":
        return model
    if embedding != "mlp":
        raise ValueError("embedding must be 'none' or 'mlp'")
    from sbi.neural_nets.embedding_nets import FCEmbedding

    emb = FCEmbedding(
        input_dim=spec.n_obs,
        output_dim=embedding_dim,
        num_layers=embedding_layers,
        num_hiddens=embedding_hidden,
    )
    if method == "npe":
        from sbi.neural_nets import posterior_nn

        return posterior_nn(
            model=model,
            embedding_net=emb,
            hidden_features=hidden_features,
            num_transforms=num_transforms,
        )
    if method == "fmpe":
        from sbi.neural_nets import flowmatching_nn

        return flowmatching_nn(model=model, embedding_net=emb, hidden_features=hidden_features)
    raise ValueError("method must be 'npe' or 'fmpe'")


def simulate_dataset(spec: AmortizedWK2Spec, n_sims: int, seed: int = 0):
    """Draw ``(theta, x)`` training pairs from the prior + WK2 simulator."""

    rng = np.random.default_rng(seed)
    theta = sample_prior(spec, n_sims, rng)
    x = simulate_batch(spec, theta, rng)
    return theta, x


class AmortizedNPE:
    """A trained amortized posterior over the WK2 hard block (+ analytic mu_wk2)."""

    def __init__(self, spec: AmortizedWK2Spec, posterior, inference=None):
        self.spec = spec
        self.posterior = posterior
        self.inference = inference

    def sample(self, y: np.ndarray, n: int = 1000, seed: int = 0) -> np.ndarray:
        """Posterior samples of the hard block for observed ``y``; shape (n, dim)."""

        import torch

        x_obs = torch.as_tensor(np.asarray(y, dtype=float).reshape(-1), dtype=torch.float32)
        torch.manual_seed(seed)
        s = self.posterior.sample((n,), x=x_obs, show_progress_bars=False)
        return s.detach().cpu().numpy()

    def sample_with_mu(
        self,
        y: np.ndarray,
        n: int = 1000,
        seed: int = 0,
        mu_prior: tuple[float, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Joint posterior draws of the hard block plus the analytic ``mu_wk2``.

        For each hard-block draw, ``mu_wk2`` is sampled from its exact Gaussian
        conditional given that draw and ``y`` (CONJUGACY.md §1b).
        """

        theta = self.sample(y, n=n, seed=seed)
        rng = np.random.default_rng(seed)
        pm_, ps_ = (mu_prior if mu_prior is not None else (None, None))
        mu = np.empty(theta.shape[0])
        for j in range(theta.shape[0]):
            m1, s1 = recover_mu_wk2(self.spec, theta[j], y, prior_mean=pm_, prior_sd=ps_)
            mu[j] = rng.normal(m1, s1)
        out = {name: theta[:, k] for k, name in enumerate(self.spec.param_names)}
        out["mu_wk2"] = mu
        return out


def train_npe(
    spec: AmortizedWK2Spec,
    n_sims: int = 20000,
    method: str = "npe",
    density_estimator: str | None = None,
    embedding: str = "mlp",
    embedding_dim: int = 20,
    embedding_hidden: int = 80,
    embedding_layers: int = 4,
    hidden_features: int = 64,
    num_transforms: int = 6,
    seed: int = 0,
    dataset: tuple[np.ndarray, np.ndarray] | None = None,
    show_progress: bool = False,
    device: str = "cpu",
    **train_kwargs,
) -> AmortizedNPE:
    """Train an amortized posterior estimator over the hard block.

    ``method="npe"`` uses a discrete normalizing flow (default arch ``"nsf"``);
    ``method="fmpe"`` uses flow matching (a continuous flow, default arch
    ``"mlp"``). Both share the simulator, embedding net, the analytic ``mu_wk2``
    recovery, and the evaluation code — only the estimator/sampler differ.
    ``dataset`` reuses pre-simulated ``(theta, x)``; ``train_kwargs`` go to
    ``.train`` (e.g. ``max_num_epochs``).
    """

    torch, classes, BoxUniform = _require_torch_sbi()
    if method not in classes:
        raise ValueError(f"method must be one of {sorted(classes)}")
    torch.manual_seed(seed)

    theta, x = dataset if dataset is not None else simulate_dataset(spec, n_sims, seed=seed)

    model = density_estimator or ("nsf" if method == "npe" else "mlp")
    prior = BoxUniform(
        low=torch.as_tensor(spec.low, dtype=torch.float32),
        high=torch.as_tensor(spec.high, dtype=torch.float32),
    )
    estimator_arg = _build_density_estimator(
        method, spec, model, embedding, embedding_dim, embedding_hidden,
        embedding_layers, hidden_features, num_transforms,
    )
    inference = classes[method](
        prior=prior,
        density_estimator=estimator_arg,
        device=device,
        show_progress_bars=show_progress,
    )
    theta_t = torch.as_tensor(np.asarray(theta), dtype=torch.float32)
    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    estimator = inference.append_simulations(theta_t, x_t).train(**train_kwargs)
    posterior = inference.build_posterior(estimator)
    return AmortizedNPE(spec, posterior, inference)
