"""Discrete flux and consistency tests for the open orbit correction."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

from gyaradax.operators.open_orbit import OpenOrbit


def slab(ns):
    # A two-speed local charge response mixes incoming and outgoing velocity bins.
    shape = (1, 2, 1, ns, 1, 1)
    mass = jnp.ones(shape)
    speeds = np.array([-1., 2.])
    response = np.array([.7, .3])
    column = jnp.asarray(response).reshape(1, 2, 1, 1, 1, 1)
    pre = dict(bessel=mass, upar=jnp.asarray(speeds).reshape(column.shape) * mass,
               utrap=0., dvp=1., sgr_dist=1/ns, phi_weight=column, phi_diag=-1.,
               par_stencil_class=np.r_[0, 1, np.full(ns-4, 2), 3, 4][:, None, None])
    orbit = OpenOrbit(pre, mass, column * mass)
    # Independent generalized eigenproblem U h = lambda H^-1 h in physical units.
    inv_h = np.linalg.inv(np.eye(2) + np.outer(response, response))
    lam, modes = eigh(np.diag(speeds), inv_h)
    return orbit, modes, lam, inv_h, speeds, shape


@pytest.mark.parametrize("ns", [12, 31])
def test_open_work_equals_absolute_characteristic_flux(ns):
    orbit, modes, lam, inverse, _, shape = slab(ns)
    rng = np.random.default_rng(ns)
    h = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    work = np.vdot(orbit.metric * h, orbit(jnp.asarray(h))).real
    trace = h.reshape(2, ns)
    expected = []
    for edge, inner, normal in ((0, 1, -1), (-1, -2, 1)):
        z = modes.T @ inverse @ (1.5 * trace[:, edge] - .5 * trace[:, inner])
        outward = -normal * lam
        expected.append([np.maximum(outward, 0) @ abs(z)**2 / 2,
                         np.maximum(-outward, 0) @ abs(z)**2 / 2])
    np.testing.assert_allclose(orbit.face_losses(h), expected, atol=1e-13)
    np.testing.assert_allclose(work, -np.sum(expected), atol=1e-13)


def test_manufactured_outgoing_trace_converges_at_both_ends():
    errors = []
    flux_errors = []
    for ns in (16, 32, 64):
        orbit, modes, lam, _, speeds, shape = slab(ns)
        s = (np.arange(ns) + .5) / ns
        # The positive RHS characteristic exits on the left and the negative one on the right.
        left, right = modes[:, 1:2], modes[:, :1]
        h = left * (1-s)**2 + right * s**2
        derivative = -2 * left * (1-s) + 2 * right * s
        got = np.asarray(orbit(jnp.asarray(h.reshape(shape)))).reshape(2, ns)
        errors.append(np.max(abs(got - speeds[:, None] * derivative)))
        work = np.vdot(orbit.metric * h.reshape(shape), got.reshape(shape)).real
        flux_errors.append(abs(work + (lam[1] - lam[0]) / 2))
    assert np.all(np.diff(np.log2(errors)) < -.95)
    assert np.all(np.diff(np.log2(flux_errors)) < -1.95)


@pytest.mark.parametrize("compression", [False, True])
def test_electromagnetic_field_solve_and_replacement_work(compression):
    from dataclasses import replace

    from conftest import noisy_case
    from gyaradax.backends import create_ops
    from gyaradax.operators.fields import g_to_f
    from gyaradax.operators.open_orbit import without_native_orbit
    from gyaradax.operators.precompute import linear_precompute

    g, geo, p, _ = noisy_case(
        "em/nl_em_apar.yaml", dict(ns=24, nperiod=2, nkx=1, nky=1, nvpar=8, nmu=4, krhomax=.07),
        overrides=dict(non_linear=False, nlbpar=compression, disp_par=.7),
    )
    pre = linear_precompute(geo, p)
    off = replace(p, disp_par=0.)
    undamped = linear_precompute(geo, off)
    other = without_native_orbit(pre, undamped)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    phi, apar, bpar = ops.compute_fields(g, geo, p, pre)
    f = g_to_f(g, apar, p, pre)
    maxwell = (p.signz / p.tmp).reshape(-1, 1, 1, 1, 1, 1) * pre["fmaxwl"]
    mass = ((p.tmp * p.de).reshape(-1, 1, 1, 1, 1, 1) * geo["intvp"].reshape(1, -1, 1, 1, 1, 1)
            * geo["intmu"].reshape(1, 1, -1, 1, 1, 1) / (abs(geo["ffun"].reshape(-1, 1, 1)) * pre["fmaxwl"]))
    orbit = OpenOrbit(pre, mass, maxwell)
    h = orbit.conjugate(f, phi, bpar)
    # Probe arbitrary physical f, including fields, trapping and both end stencils.
    work = np.vdot(orbit.metric * h, orbit(h)).real
    loss = np.asarray(orbit.face_losses(h))
    assert np.all(loss > 0)
    np.testing.assert_allclose(work, -loss.sum(), rtol=2e-12)

    native = ops.linear_rhs(f, phi, geo, p, pre, apar=apar, bpar=bpar)
    rest = ops.linear_rhs(f, phi, geo, p, other, apar=apar, bpar=bpar)
    ops._linear_rhs_core = ops._linear_rhs_terms
    terms = ops.linear_rhs(f, phi, geo, off, undamped, apar=apar, bpar=bpar)
    target = sum(terms[key] for key in ("I_par_streaming_plus_diss", "IV_trapping",
                                       "VII_landau_phi", "X_bpar_par"))
    np.testing.assert_allclose(native - rest, target, atol=1e-14)
