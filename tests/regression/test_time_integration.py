"""Time integration and finite-spectrum validation."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gyaradax.core.params import GKParams
from gyaradax.solver.rk4 import default_state

pytestmark = pytest.mark.verification


def _drift_pair(direction):
    """Finite velocity K7 with no parallel variation. Build the six-state generator."""
    from scipy.special import i0e, j0

    from gyaradax.operators.precompute import stage_coefficients
    from verification.sbp_slab import periodic_geometry

    k = 0.5
    g = periodic_geometry(8, 1, 1, 0.0, k, 2, 3, 1.8, 1.0)
    g.update(
        krho=jnp.array([k]),
        efun=jnp.full(8, float(direction)),
        dfun=g["dfun"].at[:, 1].set(float(direction)),
    )
    p = GKParams(
        backend="jax",
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        sbp_damping="upwind",
        sbp_disp=0.0,
        disp_vp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        rlt=8.0,
        rln=0.0,
        mixed_precision=False,
        disable_per_ky_norm=True,
    )
    v = np.array([-0.9, 0.9])[:, None]
    r = np.array([0.3, 0.9, 1.5])
    fm = np.exp(-(v**2) - r**2) / np.pi**1.5
    j = j0(k * r)
    weight = 1.8 * 2 * np.pi * r * 0.6
    response = np.tile(weight * j / (2 - i0e(k**2 / 2)), 2)
    drift = k * (v**2 + r**2 / 2)
    gradient = 8 * k * (v**2 + r**2 - 1.5)
    matrix = (
        1j * direction * (np.outer((gradient - drift) * j * fm, response) - np.diag(drift.ravel()))
    )
    values, vectors = np.linalg.eig(matrix)
    pair = [values.real.argmax(), values.real.argmin()]
    assert values[pair[0]].real > 0.5 and values[pair[1]].real < -0.5
    return g, p, stage_coefficients(g, p), values[pair], vectors[:, pair].T.reshape(2, 2, 3)


def test_discrete_signed_spectrum_and_rk4():
    from gyaradax.solver.eigenvalue import eigensolve_linear
    from verification.common import matrix_pencil
    from verification.operators import Collocated

    for direction in (1, -1):
        g, p, pre, values, modes = _drift_pair(direction)
        for which, exact, mode in zip(("LR", "SR"), values, modes):
            found, _, residual = eigensolve_linear(
                g,
                p,
                pre=pre,
                k=2,
                mode="rhs",
                which=which,
                ncv=48,
                tol=1e-12,
                return_residuals=True,
            )
            print("spectrum", exact, found)
            assert_allclose(found[0], exact, rtol=0, atol=1e-11)
            assert residual[0] < 1e-11
            start = jnp.broadcast_to(jnp.asarray(mode)[..., None, None, None], (2, 3, 8, 1, 1))
            errors = []
            for substeps in (1, 2, 4):
                final, trace, dt, _ = Collocated().evolve(
                    start, g, p, pre, 2.0, 32, lambda u: u[0, 0, 0, 0, 0], substeps
                )
                ratio = np.vdot(start, final) / np.vdot(start, start) / np.exp(2 * exact)
                errors.append([abs(abs(ratio) - 1), abs(np.angle(ratio)), abs(ratio - 1)])
                fitted = -1j * matrix_pencil(trace, dt * substeps, 1)[0][0]
                assert_allclose(fitted, exact, atol=2e-7 / substeps**4, rtol=0)
            print("RK4 amplitude, phase and complex error", np.asarray(errors))
            ratios = np.asarray(errors[:-1]) / np.asarray(errors[1:])
            assert np.all((ratios > 12) & (ratios < 20))


def test_adaptive_electromagnetic_recurrence():
    """Separate adaptive temporal error from the spatial error of the travelling pump."""
    from dataclasses import replace

    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.rk4 import gksolve
    from verification.sbp_slab import evolve, recurrence_launch, slab

    g, p = slab(24, kx=1.0, mass_ratio=1.0, sidebands=8)
    pre = linear_precompute(g, p)
    initial, period, exact = recurrence_launch(g, p)
    start = jnp.asarray(initial)
    errors = []
    for steps in (80, 160):
        # approach the step ceiling from below over one period
        q = replace(p, adaptive_dt=True, dt=1.0025 * period / steps)
        launch = replace(default_state(2), next_dt=jnp.float64(0.9 * q.dt))
        out, _, state, info = gksolve(start, g, q, launch, steps, pre, True)
        time = float(state.time)
        dt = np.asarray(info["dt_used"])
        fine = evolve(start, g, p, pre, time / (8 * steps), 8 * steps)
        neutral = np.asarray(out[:, 0, 0, :, :, 1])
        errors.append(np.linalg.norm(out - fine) / np.linalg.norm(fine))
        physical = np.linalg.norm(neutral - exact(time)) / np.sqrt(2 * len(g["sgrid"]))
        print("recurrence", steps, time / period, dt.min(), dt.max(), physical, errors[-1])
        assert_allclose(time, dt.sum(), atol=1e-14, rtol=0)
        assert np.ptp(dt) > 1e-6 * dt[0]
        assert 0.98 < time / period < 1.02
        assert physical < 0.03
    assert errors[1] < errors[0] / 10
