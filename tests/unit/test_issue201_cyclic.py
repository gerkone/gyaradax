"""Phase-tiling regression for the three-turn 3559 benchmark operator."""
from importlib import import_module

import jax.numpy as jnp
import numpy as np

from conftest import noisy_case
from gyaradax.backends import create_ops
from gyaradax.geometry.topology import _build_parallel_shift_maps, _build_pos_par_grid_classes
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import linear_precompute
from scripts.issue201_charge_filter import make_charge_correction

benchmark = import_module("investigations.issue-201.scripts.benchmark_3559")


def test_cyclic_rhs_equals_middle_of_phase_tiled_open_chain():
    # Keep ns distinct from every velocity, species, tensor, and tap dimension.
    ns = 24
    g, geo, params, _ = noisy_case(
        "em/nl_em_apar.yaml",
        dict(ns=ns, nperiod=2, nkx=1, nky=1, nvpar=8, nmu=4, krhomax=.07),
        overrides=dict(non_linear=False),
    )
    pre = linear_precompute(geo, params)
    native_omega = pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"]
    # Isolate the parallel operator from the separate CGYRO coefficient substitutions.
    phase = np.exp(-2j * np.pi * 3 * params.q)
    actual = benchmark.make_rhs(geo, params, pre, phase, native_omega, 0.)(g)

    extended = dict(geo)
    for name, value in geo.items():
        if ns in np.shape(value):
            extended[name] = jnp.concatenate([value] * 3, axis=value.shape.index(ns))
    open_link = np.array([[-1]])
    extended["pos_par_grid_class"] = _build_pos_par_grid_classes(open_link, open_link, 3 * ns)
    extended["s_shift"], extended["kx_shift"], extended["valid_shift"] = (
        _build_parallel_shift_maps(open_link, open_link, -1, 3 * ns)
    )
    long_pre = linear_precompute(extended, params)
    ops = create_ops(long_pre, backend="jax", mixed_precision=False)
    tiled = jnp.concatenate([g / phase, g, g * phase], axis=3)
    phi, apar = ops.compute_fields(tiled, extended, params, long_pre)[:2]
    f = g_to_f(tiled, apar, params, long_pre)
    rate = (ops.linear_rhs_from_g(tiled, phi, extended, params, long_pre, apar=apar)
            + make_charge_correction(extended, params, long_pre)(f))
    np.testing.assert_allclose(actual, rate[:, :, :, ns:2 * ns], rtol=2e-12, atol=1e-14)
