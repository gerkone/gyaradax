"""Phase-tiling and free-energy checks for the cyclic 3559 benchmark operator."""
from dataclasses import replace
from importlib import import_module

import jax.numpy as jnp
import numpy as np
import pytest

from conftest import noisy_case
from gyaradax.backends import create_ops
from gyaradax.geometry.topology import _build_parallel_shift_maps, _build_pos_par_grid_classes
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import linear_precompute

benchmark = import_module("investigations.issue-201.scripts.benchmark_3559")


def small_case():
    # Keep ns distinct from every velocity, species, tensor, and tap dimension.
    g, geo, params, _ = noisy_case(
        "em/nl_em_apar.yaml",
        dict(ns=24, nperiod=2, nkx=1, nky=1, nvpar=8, nmu=4, krhomax=.07),
        overrides=dict(non_linear=False),
    )
    return g, geo, params, linear_precompute(geo, params)


def test_cyclic_rhs_equals_middle_of_phase_tiled_open_chain():
    g, geo, params, pre = small_case()
    ns = pre["phi_diag"].shape[0]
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
    damping = benchmark.make_square(extended, params, long_pre, None)[0]
    off = replace(params, disp_par=0.)
    off_pre = linear_precompute(extended, off)
    ops = create_ops(off_pre, backend="jax", mixed_precision=False)
    tiled = jnp.concatenate([g / phase, g, g * phase], axis=3)
    phi, apar = ops.compute_fields(tiled, extended, off, off_pre)[:2]
    f = g_to_f(tiled, apar, off, off_pre)
    rate = ops.linear_rhs_from_g(tiled, phi, extended, off, off_pre, apar=apar) + damping(f)
    np.testing.assert_allclose(actual, rate[:, :, :, ns:2 * ns], rtol=2e-12, atol=1e-14)


@pytest.mark.parametrize("cyclic", [True, False])
def test_square_work_is_the_negative_curvature_loss(cyclic):
    _, geo, params, pre = small_case()
    wrap = np.exp(-2j * np.pi * 3 * params.q) if cyclic else None
    _, w, wk, second, adjoint = benchmark.make_square(geo, params, pre, wrap)
    rng = np.random.default_rng(3559)
    f, h = (jnp.asarray(rng.normal(size=w.shape) + 1j * rng.normal(size=w.shape)) for _ in range(2))
    d = -adjoint(wk * second(f)) / w
    np.testing.assert_allclose(jnp.vdot(w * f, d).real, -jnp.sum(wk * abs(second(f)) ** 2), rtol=1e-12)
    e = -adjoint(wk * second(h)) / w
    np.testing.assert_allclose(jnp.vdot(w * h, d), jnp.conj(jnp.vdot(w * f, e)), rtol=1e-12)


def test_skew_orbit_cancels_the_measured_transport_work():
    g, geo, params, pre = small_case()
    phase = np.exp(0.73j)
    omega = pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"]
    baseline = benchmark.make_rhs(geo, params, pre, phase, omega, 0.)
    corrected = benchmark.make_rhs(geo, params, pre, phase, omega, 0., skew_orbit=True)
    _, mass, *_ = benchmark.make_square(geo, params, pre, phase)
    off = replace(params, disp_par=0.)
    off_pre = linear_precompute(geo, off)
    ops = create_ops(off_pre, backend="jax", mixed_precision=False)
    phi, apar = ops.compute_fields(g, geo, off, off_pre)[:2]
    f = g_to_f(g, apar, off, off_pre)
    response = (pre["signz0"]/pre["tmp0"])[:, None, None, None, None, None] * pre["fmaxwl"] * pre["bessel"]
    h = f + response * phi
    # Extract the measured orbit work from the production stencils plus their cyclic end rows.
    ops._linear_rhs_core = ops._linear_rhs_terms
    terms = ops.linear_rhs(f, phi, geo, off, off_pre, apar=apar)
    rows, ends = benchmark.cyclic_streaming_rows(off_pre, phase)
    orbit = (terms["I_par_streaming_plus_diss"] + terms["VII_landau_phi"]
             + terms["IV_trapping"]).at[:, :, :, rows].add(ends(f, phi))
    before = jnp.vdot(mass*h, orbit).real
    removed = jnp.vdot(mass*h, baseline(g) - corrected(g)).real
    assert abs(before) > 1e-12 * jnp.linalg.norm(mass*h) * jnp.linalg.norm(orbit)
    np.testing.assert_allclose(removed, before, rtol=2e-10, atol=0)
