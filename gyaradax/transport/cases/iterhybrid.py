"""TORAX's iterhybrid_predictor_corrector example with ql-gyx in place of QLKNN.

Load `CONFIG` with `torax.ToraxConfig.from_dict(gyaradax.transport.cases.iterhybrid.CONFIG)`.
Because the shipped config uses `dispatch="host"` (multi-GPU CUDA fan-out), wrap
`torax.run_simulation` in `with jax.default_device(jax.devices("cpu")[0]):` on GPU nodes.
"""

import copy

from torax.examples import iterhybrid_predictor_corrector

import gyaradax.transport  # noqa: F401

QL = {
    "model_name": "ql-gyx",
    "rho_min": 0.15,
    "rho_max": 0.95,
    "rho_match": (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    "kinetic": True,
    "rule": "sat2",
    "backend": "cuda",
    "fused_linear": True,
    "linear_time": 30.0,
    "spinup_time": 500.0,
    "warm_start": True,
    "DV_effective": True,
    "An_min": 0.05,
}

CONFIG = copy.deepcopy(iterhybrid_predictor_corrector.CONFIG)
CONFIG["transport"]["core_transport_models"] = {
    "turbulent" if name == "qlknn" else name: QL if name == "qlknn" else model
    for name, model in CONFIG["transport"]["core_transport_models"].items()
}
CONFIG["time_step_calculator"]["max_steps"] = 2000
