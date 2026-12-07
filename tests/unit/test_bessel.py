import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special as ss

from conftest import config_path
from gyaradax.core.constants import EPS
from gyaradax.core.params import GKParams, gkparams_from_config, load_config
from gyaradax.geometry import (
    build_topology,
    compute_continuous_geometry,
    compute_geometry_from_config,
)
from gyaradax.operators.bessel import j0, j1_hat
from gyaradax.operators.precompute import linear_precompute


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order,fn", [(0, j0), (1, j1_hat)])
def test_gyroaverage_matches_scipy(dtype, order, fn):
    joins = np.arange(2, 27, 4, dtype=dtype)
    roots = ss.jn_zeros(order, 80).astype(dtype)
    positive = np.concatenate(
        [
            np.geomspace(1e-14, 1, 1000),
            np.linspace(1, 200, 4001),
            np.geomspace(200, 1e8, 1000),
            roots,
            np.nextafter(roots, dtype(0)),
            np.nextafter(roots, dtype(np.inf)),
            [60.22414810990433, 100.0],
            joins,
            np.nextafter(joins, dtype(0)),
            np.nextafter(joins, dtype(np.inf)),
        ]
    ).astype(dtype)
    x = np.concatenate([-positive, [dtype(0)], positive])
    r = np.abs(x.astype(np.float64))
    ref = ss.jv(order, r)
    # The low-order SciPy routines retain relative precision near the origin.
    low = r <= 24.0
    ref[low] = (ss.j0 if order == 0 else ss.j1)(r[low])
    if order == 1:
        ref = np.divide(2 * ref, r, out=np.ones_like(r), where=r != 0)
    out = np.asarray(fn(jnp.asarray(x)))
    assert out.dtype == dtype
    assert out[len(positive)] == 1
    np.testing.assert_allclose(out, ref, rtol=0, atol=8 * np.finfo(dtype).eps)
    # Compare in units of the envelope, meaningful even at a Bessel zero.
    envelope_scale = np.maximum(1, r) ** (0.5 + order)
    np.testing.assert_allclose((out - ref) * envelope_scale, 0, atol=32 * np.finfo(dtype).eps)


def test_gyroaverage_against_high_precision():
    # GNU MPFR at 256-bit precision, rounded once after computing 2 J1(x)/x.
    x = jnp.array([0.5, 1, 2, 24, 60.22414810990433, 100, 1e4, 1e8, 1e12])
    ref_j0 = [
        0.9384698072408129,
        0.7651976865579666,
        0.22389077914123567,
        -0.056230274166859266,
        -0.09952476460928576,
        0.019985850304223122,
        -0.0070961603533888015,
        3.206029534041208e-5,
        1.0167125050040682e-7,
    ]
    ref_j1_hat = [
        0.9690738306994956,
        0.880101171489867,
        0.5767248077568734,
        -0.012836505431926768,
        0.0008291688215404623,
        -0.001542907040282243,
        7.294901511059161e-7,
        1.4612782363103709e-12,
        -1.5827605367700881e-18,
    ]
    for fn, ref in [(j0, ref_j0), (j1_hat, ref_j1_hat)]:
        compiled = jax.jit(jax.vmap(fn))
        assert "callback" not in compiled.lower(x).as_text()
        batched = compiled(x)
        np.testing.assert_allclose(batched, ref, atol=0, rtol=2e-15)


@pytest.mark.parametrize("order,fn", [(0, j0), (1, j1_hat)])
def test_gyroaverage_derivatives(order, fn):
    joins = np.arange(2.0, 27.0, 4.0)
    positive = np.r_[0.0, 1e-14, 0.1, np.linspace(0.1, 100, 1001), 1e8, 1e12,
                     joins, np.nextafter(joins, 0), np.nextafter(joins, np.inf)]
    x = jnp.asarray(np.r_[-positive, positive])
    _, tangent = jax.jvp(fn, (x,), (jnp.ones_like(x),))
    # dJ0/dx = -J1, d(2 J1/x)/dx = -2 J2/x.
    expected = -ss.jv(order + 1, x)
    if order == 1:
        expected = np.divide(2 * expected, x, out=np.zeros_like(expected), where=np.asarray(x) != 0)
    reverse = jax.jit(jax.grad(lambda u: jnp.sum(fn(u))))(x)
    scale = np.maximum(1, np.abs(x)) ** (0.5 + order)
    for result in (tangent, reverse):
        np.testing.assert_allclose((result - expected) * scale, 0, atol=32 * np.finfo(float).eps)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_low_precision_inputs(dtype):
    x = jnp.array([0, 0.125, 9.5, 24.5, 100], dtype=dtype)
    for fn, reference in [(j0, ss.j0), (j1_hat, lambda r: 2 * ss.j1(r) / r)]:
        out = fn(x)
        assert out.dtype == dtype and float(out[0]) == 1
        expected = reference(np.asarray(x[1:], dtype=np.float64))
        np.testing.assert_array_equal(np.asarray(out[1:]), np.asarray(expected.astype(dtype)))


@pytest.mark.parametrize("kinetic", [False, True])
def test_high_shear_precompute_tables(kinetic):
    config = (
        "kinetic/nonlinear/low_te_gradient.yaml"
        if kinetic else "adiabatic/nonlinear/itg_high_shear.yaml"
    )
    cfg = load_config(config_path(config))
    params = gkparams_from_config(cfg, nlbpar=kinetic, beta=0.01 if kinetic else 0.0)
    geom = compute_geometry_from_config(cfg)
    pre = linear_precompute(geom, params)

    ky, kx = np.meshgrid(geom["krho"], geom["kxrh"])
    gyy, gxy, gxx = np.asarray(geom["little_g"]).T[:, :, None, None]
    k = np.sqrt(np.maximum(ky**2 * gyy + 2 * ky * kx * gxy + kx**2 * gxx, EPS))
    mu = np.asarray(geom["mugr"])[:, None]
    vperp = np.sqrt(2 * mu / np.asarray(geom["bn"]))
    species = np.atleast_1d(np.asarray(params.mas) * params.vthrat / params.signz)
    x = species[:, None, None, None, None] * vperp[:, :, None, None] * k
    if not kinetic:
        assert np.max(x) == pytest.approx(60.22414810990433)
    actual = np.asarray(pre["bessel"]).reshape(x.shape)
    np.testing.assert_allclose(actual, ss.jv(0, x), rtol=0, atol=8e-15)
    if kinetic:
        reference = np.where(k < 1e-5, 0.5, 2 * ss.jv(1, x) / x)
        factor = (2 * np.asarray(params.tmp) / params.signz)[:, None] * mu.T
        actual = np.asarray(pre["bpar_chi_factor"]).reshape(x.shape)
        normalized = actual / factor[:, :, None, None, None]
        np.testing.assert_allclose(normalized, reference, rtol=0, atol=8e-15)


def test_fixed_topology_precompute_shear_gradient():
    topo = build_topology(9, 4, 2, 8)
    params = GKParams(adiabatic_electrons=True)

    def edge_weight(shear):
        geom = compute_continuous_geometry(
            q=4.57, shat=shear, eps=0.19, ns=8, nkx=9, nky=4, nvpar=4, nmu=4,
            ikxspace=2, krhomax=1.4, topology=topo,
        )
        return linear_precompute(geom, params)["bessel"][0, -1, 0, -1, -1]

    shear, step = 3.07514, 1e-5
    finite_difference = (edge_weight(shear + step) - edge_weight(shear - step)) / (2 * step)
    derivative = jax.jit(jax.grad(edge_weight))(shear)
    assert abs(derivative) > 1e-4
    np.testing.assert_allclose(derivative, finite_difference, rtol=2e-7)
