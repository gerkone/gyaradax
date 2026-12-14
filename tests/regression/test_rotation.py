"""Isolate signed rotation and pressure contributions to the production RHS."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import j0

from gyaradax.backends import create_ops
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import stage_coefficients
from verification import orbit_theory as ot
from verification.coupling import SPECIES, kinetic_params

pytestmark = pytest.mark.verification


@pytest.mark.parametrize("model", ["circ", "miller"])
def test_signed_rotation_and_pressure(model):
    shape = {"kappa": ot.KAPPA} if model == "miller" else {}
    g = compute_geometry(
        ot.Q, 0.0, ot.EPS, 16, 3, 2, 6, 3, kxmax=0.6, krhomax=ot.KTH, geom_type=model, **shape
    )
    p = replace(kinetic_params(electromagnetic=False), non_linear=False)
    b, hx, kyhy, pressure, flow, k = ot.rotation_profiles(model)(np.asarray(g["sgrid"]))
    m, z, t = np.asarray(SPECIES).T[:, :, None, None, None]
    speed = np.sqrt(t / m)
    v = np.asarray(g["vpgr"])[:, None, None]
    mu = np.asarray(g["mugr"])[:, None]
    f = jnp.ones((2, 6, 3, 16, 3, 2), complex)
    phi = jnp.ones(f.shape[-3:], complex)

    def rhs(q, distribution, potential):
        pre = stage_coefficients(g, q)
        ops = create_ops(pre, q)
        return np.asarray(ops.linear_rhs(distribution, potential, g, q, pre))

    def check(name, measured, target):
        rel = np.max(abs(measured - target)) / np.max(abs(target))
        print(model, name, "relative max residual", rel)
        # Miller uses finite-grid interpolation. The circular angle inversion
        # uses ten fixed-point steps, with error bounded by EPS**11.
        assert rel < (2e-6 if model == "miller" else 5e-8)

    base = rhs(p, f, 0 * phi)
    for omega in (-0.3, 0.3):
        difference = rhs(replace(p, vcor=omega), f, 0 * phi) - base
        scale = -2j * m * speed * omega * v / z
        check("Coriolis x", difference[..., 2, 0], scale * 0.6 * hx)
        check("Coriolis y", difference[..., 1, 1], scale * kyhy)
        np.testing.assert_allclose(difference, -difference[:, ::-1], atol=2e-13)
    for policy in ("full_drift", "curv_only"):
        for beta_prime in (-0.17, 0.17):
            q = replace(p, betaprime=beta_prime, drift_gradp_type=policy)
            difference = rhs(q, f, 0 * phi) - base
            ed = v**2 if policy == "full_drift" else v**2 + mu * b
            check(policy, difference[..., 1, 1], -1j * beta_prime * t / z * ed * pressure)
            np.testing.assert_allclose(difference[..., 0], 0, atol=2e-13)
    gradients = np.array([0.3, -0.5])
    fm = np.exp(-(v**2) - 2 * mu * b) / np.pi**1.5
    gyro = j0(np.sqrt(2 * mu * m * t / b) * k / z)
    drive = -2j * flow * v * gradients[:, None, None, None] / speed * fm * gyro
    baseline = rhs(p, 0 * f, phi)
    for sign in (-1, 1):
        q = replace(p, uprim=jnp.asarray(sign * gradients))
        difference = rhs(q, 0 * f, phi) - baseline
        check("flow drive", difference[..., 1, 1], sign * drive)
        np.testing.assert_allclose(difference[..., 0], 0, atol=2e-13)
