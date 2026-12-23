"""N2–N4. Quantitative nonlinear interaction tests on the production JAX path."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.special import i0e, j0, jv

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.solver.cfl import advection_bound
from gyaradax.solver.rk4 import default_state, gksolve
from verification.coupling import kinetic_slab, potential_factors, triad_spectrum, zonal_triad
from verification.sbp_slab import evolve, slab

pytestmark = pytest.mark.verification


def test_n2_signed_interactions():
    g, p = kinetic_slab(6, 3)
    pre = stage_coefficients(g, p)
    ops = create_ops(pre, p)
    # A real zonal pump at ±p and a complex carrier at q generate q±p.
    f = np.zeros((2, 6, 3, 8, 3, 3), complex)
    fp = (0.7 - 0.2j) * np.asarray(pre.species.fmaxwl)[..., 0, 0]
    fq = (0.3 + 0.4j) * (1 + np.asarray(g["vpgr"])[None, :, None, None]) * fp
    f[..., 2, 0], f[..., 0, 0], f[..., 1, 1] = fp, fp.conj(), fq
    field = np.zeros((8, 3, 3), complex)
    a, b = 0.2 + 0.9j, 0.5 - 0.3j
    field[:, 2, 0], field[:, 0, 0], field[:, 1, 1] = a, a.conjugate(), b
    for channel in range(3):
        phi, apar, bpar = [
            jnp.asarray(field) if i == channel else jnp.zeros_like(field) for i in range(3)
        ]
        actual = ops.nonlinear_term_iii(jnp.asarray(f), phi, apar=apar, bpar=bpar)
        chi_p = potential_factors(g, 0.6)[channel, ..., None] * a
        chi_q = potential_factors(g, 0.4)[channel, ..., None] * b
        expected = np.zeros_like(f)
        expected[..., 2, 1] = 0.24 * (chi_p * fq - chi_q * fp)
        expected[..., 0, 1] = -0.24 * (chi_p.conj() * fq - chi_q * fp.conj())
        assert np.min(np.max(abs(expected), axis=(1, 2, 3, 4, 5))) > 1e-5
        print("N2", channel, "max residual", np.max(abs(actual - expected)))
        assert_allclose(actual, expected, atol=2e-14, rtol=2e-13)


def test_n3_zonal_generation_and_adaptive_transfer():
    g, p = kinetic_slab(6, 3, width=2, ny=2, electromagnetic=False)
    # reduce the streaming bound for this parallel-constant state
    g.update(ffun=jnp.full(8, 0.002))
    p = replace(p, adaptive_dt=True, dt=1.0)
    pre = linear_precompute(g, p)
    ops = create_ops(pre, p)
    initial, potential, rhs = zonal_triad(g)
    u = jnp.asarray(triad_spectrum(initial))
    phi = ops.compute_fields(u, g, p)[0]
    rate = ops.nonlinear_term_iii(u, phi)
    prediction = rhs(0, initial.ravel()).reshape(initial.shape)
    assert_allclose(rate, triad_spectrum(prediction), atol=1e-13, rtol=2e-13)
    zonal = ops.compute_fields(rate, g, p)[0][:, 4, 0]
    assert abs(potential(prediction)[2]) > 1e-3
    assert_allclose(zonal, potential(prediction)[2], atol=2e-13, rtol=1e-13)
    print("N3 zonal derivative", complex(zonal[0]))
    errors = []
    bracket = float(advection_bound(phi, None, None, pre))
    for fraction, steps in ((0.15, 12), (0.075, 24), (0.0375, 48)):
        # start below the ceiling so that the controller changes the step
        run = replace(p, dt=fraction * np.sqrt(8) / bracket)
        start = replace(default_state(2), next_dt=jnp.float64(0.8 * run.dt))
        out, (phi, _), state, info = gksolve(u, g, run, start, steps, pre, True)
        dt = np.asarray(info["dt_used"])
        assert_allclose(state.time, sum(dt), atol=2e-14, rtol=0)
        assert np.ptp(dt) > 0.001 * dt[0] and np.all(dt > 0)
        assert np.all(dt <= np.minimum(info["dt_lin"], run.dt)) and np.all(dt < info["dt_edge"])
        ref = solve_ivp(rhs, (0, sum(dt)), initial.ravel(), method="DOP853", rtol=1e-12, atol=1e-14)
        assert ref.success
        target = ref.y[:, -1].reshape(initial.shape)
        assert abs(potential(target)[2]) > 0.01
        errors.append(np.linalg.norm(out - triad_spectrum(target)) / np.linalg.norm(u))
        print("adaptive N3", fraction, dt.min(), dt.max(), sum(dt), errors[-1])
        assert_allclose(phi[:, 4, 0], potential(target)[2], atol=2e-5, rtol=0)
    assert np.all(np.asarray(errors[1:]) < np.asarray(errors[:-1]) / 10)
    assert errors[-1] < 2e-7


def test_n4_stationary_zonal_shear():
    width = 10
    g, p = slab(8, kx=1.0, mass_ratio=1.0, sidebands=width)
    p = replace(p, nlapar=False)
    pre = stage_coefficients(g, p)
    # Unit cosine potential from an antisymmetric charge pair. Equal masses
    # make the common carrier exactly passive, including its sidebands.
    y = 2 * float(g["mugr"][0])
    j = j0(np.sqrt(y))
    w = float(g["intvp"][0] * g["intmu"][0])
    pump = (1 - i0e(0.5)) / (2 * w * j)
    u = np.zeros(np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape), complex)
    for x in (width - 1, width + 1):
        u[:, 0, 0, :, x, 0] = np.array([pump, -pump])[:, None]
    u[:, 0, 0, :, width, 1] = 1.0
    z = 1.35
    time = z / (float(g["krho"][1]) * j)
    expected = u.copy()
    expected[:, 0, 0, :, :, 1] = jv(np.arange(-width, width + 1), z)
    out = evolve(jnp.asarray(u), g, p, pre, time / 96, 96)
    print("N4 max residual", np.max(abs(out - expected)))
    assert_allclose(out, expected, atol=5e-10, rtol=0)
