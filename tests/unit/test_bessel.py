import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special as ss

from gyaradax.operators.poisson import j0, j1_hat


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order,fn", [(0, j0), (1, j1_hat)])
def test_gyroaverage_matches_scipy(dtype, order, fn):
    # Resolve oscillations, the normalization switch, and the large-x envelope.
    joins = np.array([1.0], dtype=dtype)
    positive = np.concatenate(
        [
            np.geomspace(1e-14, 1, 1000),
            np.linspace(1, 200, 4001),
            np.geomspace(200, 1e8, 1000),
            ss.jn_zeros(order, 80),
            [100.0],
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
    x = jnp.array([0.5, 1, 2, 24, 100, 1e4, 1e8, 1e12])
    ref_j0 = [
        0.9384698072408129,
        0.7651976865579666,
        0.22389077914123567,
        -0.056230274166859266,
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
        -0.001542907040282243,
        7.294901511059161e-7,
        1.4612782363103709e-12,
        -1.5827605367700881e-18,
    ]
    for fn, ref in [(j0, ref_j0), (j1_hat, ref_j1_hat)]:
        batched = jax.jit(jax.vmap(fn))(x)
        np.testing.assert_allclose(batched, ref, atol=0, rtol=2e-15)


@pytest.mark.parametrize("order,fn", [(0, j0), (1, j1_hat)])
def test_gyroaverage_jvp(order, fn):
    x = jnp.array([-100.0, -1.0, -0.1, 0.0, 2e-6, 1.0, 1.001, 100.0])
    _, tangent = jax.jvp(fn, (x,), (jnp.ones_like(x),))
    # dJ0/dx = -J1, d(2 J1/x)/dx = -2 J2/x.
    expected = -ss.jv(order + 1, x)
    if order == 1:
        expected = np.divide(2 * expected, x, out=np.zeros_like(expected), where=np.asarray(x) != 0)
    np.testing.assert_allclose(tangent, expected, rtol=2e-14, atol=2e-15)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_low_precision_inputs(dtype):
    x = jnp.array([0, 0.125, 9.5, 24.5, 100], dtype=dtype)
    for fn, reference in [(j0, ss.j0), (j1_hat, lambda r: 2 * ss.j1(r) / r)]:
        out = fn(x)
        assert out.dtype == dtype and float(out[0]) == 1
        expected = reference(np.asarray(x[1:], dtype=np.float64))
        np.testing.assert_array_equal(np.asarray(out[1:]), np.asarray(expected.astype(dtype)))
