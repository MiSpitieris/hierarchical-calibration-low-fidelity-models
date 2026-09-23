"""Efficiency-tuned PyMC port of the WK2 Stan models.

A drop-in companion to ``wk2_pymc`` with the same priors, bounds, and data
classes. The differences are computational (see ``models`` docstring) plus a
``sampling.sample`` helper that defaults to PyMC's built-in NUTS sampler.
"""

from .backend import configure_pytensor_blas

configure_pytensor_blas()

from .exact import (
    WK2TimeDiffCache,
    precompute_population_time_differences,
    precompute_wk2_time_differences,
)
from .fitc import (
    WK2InducingPoints,
    dense_fitc_logpdf_numpy,
    fitc_covariance_numpy,
    fitc_logpdf_numpy,
    make_inducing_points,
    wk2_cross_cov_delta_numpy,
    wk2_cross_cov_nodelta_numpy,
    wk2_fitc_components_delta_numpy,
    wk2_fitc_components_nodelta_numpy,
    wk2_latent_diag_delta_numpy,
    wk2_latent_diag_nodelta_numpy,
)
from .kernels import (
    WK2IndividualData,
    WK2PopulationData,
    mvn_cholesky_logpdf_numpy,
    wk2_cholesky_numpy,
    wk2_cov_delta_numpy,
    wk2_cov_nodelta_numpy,
    wk2_mean_numpy,
)
from .models import (
    build_wk2_common_delta_hierarchical_exact_fast_model,
    build_wk2_common_delta_hierarchical_fitc_model,
    build_wk2_common_delta_hierarchical_model,
    build_wk2_delta_exact_fast_model,
    build_wk2_delta_model,
    build_wk2_nodelta_exact_fast_model,
    build_wk2_nodelta_model,
    build_wk2_shared_delta_hierarchical_exact_fast_model,
    build_wk2_shared_delta_hierarchical_fitc_model,
    build_wk2_shared_delta_hierarchical_model,
)
from .sampling import available_backends, resolve_backend, sample
from .simulation import (
    WK2SimulationTruth,
    default_observation_times,
    simulate_wk2_delta_data,
    simulate_wk2_nodelta_data,
    truth_as_dict,
)
from .windkessel import (
    InflowData,
    WK3SimulationData,
    load_inflow_time,
    simulate_wk3_observations_from_inflow,
    wk2_simulate_pressure,
    wk3_simulate_pressure,
)

__all__ = [
    "InflowData",
    "WK2IndividualData",
    "WK2InducingPoints",
    "WK2PopulationData",
    "WK2SimulationTruth",
    "WK2TimeDiffCache",
    "WK3SimulationData",
    "available_backends",
    "build_wk2_common_delta_hierarchical_exact_fast_model",
    "build_wk2_common_delta_hierarchical_fitc_model",
    "build_wk2_common_delta_hierarchical_model",
    "build_wk2_delta_exact_fast_model",
    "build_wk2_delta_model",
    "build_wk2_nodelta_exact_fast_model",
    "build_wk2_nodelta_model",
    "build_wk2_shared_delta_hierarchical_exact_fast_model",
    "build_wk2_shared_delta_hierarchical_fitc_model",
    "build_wk2_shared_delta_hierarchical_model",
    "configure_pytensor_blas",
    "dense_fitc_logpdf_numpy",
    "default_observation_times",
    "fitc_covariance_numpy",
    "fitc_logpdf_numpy",
    "load_inflow_time",
    "make_inducing_points",
    "mvn_cholesky_logpdf_numpy",
    "precompute_population_time_differences",
    "precompute_wk2_time_differences",
    "resolve_backend",
    "sample",
    "simulate_wk2_delta_data",
    "simulate_wk2_nodelta_data",
    "simulate_wk3_observations_from_inflow",
    "truth_as_dict",
    "wk2_cholesky_numpy",
    "wk2_cov_delta_numpy",
    "wk2_cov_nodelta_numpy",
    "wk2_cross_cov_delta_numpy",
    "wk2_cross_cov_nodelta_numpy",
    "wk2_fitc_components_delta_numpy",
    "wk2_fitc_components_nodelta_numpy",
    "wk2_latent_diag_delta_numpy",
    "wk2_latent_diag_nodelta_numpy",
    "wk2_mean_numpy",
    "wk2_simulate_pressure",
    "wk3_simulate_pressure",
]
