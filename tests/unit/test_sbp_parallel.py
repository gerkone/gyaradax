"""Summation-by-parts stencil, face factorization and damping identities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.config import ParallelClosure
from gyaradax.core.params import GKParams
from gyaradax.operators.sbp_parallel import (
    _characteristic_form,
    _derivative,
    _even_odd_incoming,
    _face_factors,
    _parallel_stencil,
    _reflection,
    _third,
    _third_transpose,
    _zolotarev_inv_sqrt,
    block_weights,
)


@pytest.mark.verification
def test_nonseparable_face_factors():
    """Recover the full mu span with differently scaled metric factors."""
    columns = np.array([[1.0, 0], [0, 0], [0, 1.0], [0, 0], [1.0, 0], [0, 0]])
    scales = np.array([1e20, 1.0])
    faces = np.array([[0, 0, 0], [1, 1, 0]])

    def endpoints(ix, iy):
        active = columns * [1, ix]
        return None, None, [active * scales] * 2, [active / scales] * 2

    velocity = np.array([[-0.5, 1.0]])
    bases, corrections = _face_factors(faces, endpoints, velocity, 3, False)
    assert bases.shape[-1] == 3
    for i, (side, ix, iy) in enumerate(faces):
        basis = np.kron(np.eye(2), bases[i, 0])
        np.testing.assert_allclose(basis.T @ basis, np.eye(6), atol=1e-14)
        _, _, col, row = endpoints(ix, iy)
        energy = np.eye(6) + col[side] @ row[side].T
        signed = (2 * side - 1) * np.repeat(velocity, 3)
        expected = _characteristic_form(energy[None], signed[None])[0]
        np.testing.assert_allclose(
            np.diag(np.maximum(signed, 0)) + basis @ corrections[i] @ basis.T,
            expected,
            atol=1e-14,
        )


def test_face_metric_positivity():
    """Accept roundoff in a positive metric and reject a resolved negative mode."""
    signed = np.array([[-1.0, 1.0]])
    tiny = np.diag([-3.8e-17, 1.0])[None]
    assert np.isfinite(_characteristic_form(tiny, signed)).all()
    with pytest.raises(ValueError, match="positive definite"):
        _characteristic_form(np.diag([-1e-8, 1.0])[None], signed)


def test_even_odd_face_guards():
    """Check reflection apart from reciprocity and keep the general floor and zero speeds."""
    hi, lo, centre = _reflection(1, 3, 1)
    energy = np.array([[[2.0, 0.3, 0.5], [0.3, 1.5, 0.3], [0.5, 0.3, 2.0]]])
    even, odd = _even_odd_incoming(energy, np.array([0.7]), hi, lo, centre)[0]
    for normal in (-1, 1):
        signed = normal * np.array([-0.7, 0.0, 0.7])
        expected = _characteristic_form(energy, signed[None])[0] - np.diag(np.maximum(signed, 0))
        actual = np.zeros((3, 3))
        actual[np.ix_(hi, hi)] = actual[np.ix_(lo, lo)] = (even + odd) / 2
        actual[np.ix_(hi, lo)] = actual[np.ix_(lo, hi)] = (even - odd) / 2
        np.testing.assert_allclose(actual, expected, atol=2e-15)
    skewed = energy.copy()
    skewed[0, 0, 0] = 2.1
    with pytest.raises(ValueError, match="reflection symmetric"):
        _even_odd_incoming(skewed, np.array([0.7]), hi, lo, centre)
    lopsided = energy.copy()
    lopsided[0, 1, 0] = lopsided[0, 0, 1] = 0.2
    with pytest.raises(ValueError, match="reflection symmetric"):
        _even_odd_incoming(lopsided, np.array([0.7]), hi, lo, centre)
    nonreciprocal = energy.copy()
    nonreciprocal[0, 0, 2] += 1e-3
    with pytest.raises(ValueError, match="Nonreciprocal"):
        _even_odd_incoming(nonreciprocal, np.array([0.7]), hi, lo, centre)

    hi, lo, centre = _reflection(1, 2, 1)
    pairs = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2)
    tiny = (pairs.T @ np.diag([1.0, -3.8e-17]) @ pairs)[None]
    assert np.isfinite(_even_odd_incoming(tiny, np.array([1.0]), hi, lo, centre)).all()
    with pytest.raises(ValueError, match="positive definite"):
        negative = (pairs.T @ np.diag([1.0, -1e-8]) @ pairs)[None]
        _even_odd_incoming(negative, np.array([1.0]), hi, lo, centre)


@pytest.mark.verification
@pytest.mark.parametrize("ns", [8, 13])
def test_linked_polynomials_and_open_work(ns):
    """Unfold a nontrivial kx permutation into a chain with two physical ends."""
    order = np.array([2, 0, 1])
    minus = np.array([[2], [0], [-1]])
    plus = np.array([[1], [-1], [0]])
    weights = block_weights(ParallelClosure.SBP_4_2_LINKED, ns)
    sbp = _parallel_stencil(ParallelClosure.SBP_4_2_LINKED, weights, minus, plus)
    n = len(order) * ns
    eye = np.eye(n).reshape(n, len(order), ns)
    probes = eye[:, np.argsort(order)].transpose(0, 2, 1)[..., None]
    out = np.asarray(_derivative(jnp.asarray(probes), sbp))
    d = out[:, :, order, 0].transpose(0, 2, 1).reshape(n, n).T
    q = np.tile(weights, len(order))[:, None] * d
    trace = np.zeros(n)
    trace[:3] = np.array([15, -10, 3]) / 8
    face = np.outer(trace, trace)
    np.testing.assert_allclose(q + q.T, face[::-1, ::-1] - face, atol=1e-14)

    # Check both components of the fused boundary stencil and its reverse-mode
    # action against the real operator on the unfolded chain.
    rng = np.random.default_rng(42)
    z = rng.normal(size=n) + 1j * rng.normal(size=n)
    x = jnp.asarray(z.reshape(len(order), ns)[np.argsort(order)].T[..., None])

    def apply(u):
        return _derivative(u, sbp)

    y = jax.jit(apply)(x)
    adjoint = jax.linear_transpose(apply, x)(x)[0]
    for result, matrix in ((y, d), (adjoint, d.T)):
        unfolded = np.asarray(result)[:, order, 0].T.ravel()
        np.testing.assert_allclose(unfolded, matrix @ z, rtol=2e-14, atol=2e-14)

    for cut in (ns, 2 * ns):
        x = np.arange(n) + 0.5 - cut
        for k in range(3):
            slope = k * x ** max(0, k - 1)
            np.testing.assert_allclose(d @ x**k, slope, atol=3e-13)
        seam = slice(cut - 4, cut + 4)
        residual = (d @ x**3 - 3 * x**2)[seam]
        expected = np.array([105, 15, -45, -75, -75, -45, 15, 105]) / 221
        np.testing.assert_allclose(residual, expected, atol=5e-14)


@pytest.mark.verification
def test_periodic_link_spectrum():
    ns = 128
    weights = block_weights(ParallelClosure.SBP_4_2_LINKED, ns)
    link = np.zeros((1, 1), dtype=int)
    sbp = _parallel_stencil(ParallelClosure.SBP_4_2_LINKED, weights, link, link)
    eye = jnp.eye(ns)[:, :, None, None]
    d = np.asarray(_derivative(eye, sbp))[:, :, 0, 0].T
    skew = np.sqrt(weights[:, None] / weights) * d
    np.testing.assert_allclose(skew + skew.T, 0, atol=1e-14)
    radius = np.max(abs(np.linalg.eigvalsh(1j * skew)))
    assert radius == pytest.approx(1.409940775, abs=1e-9)


@pytest.mark.verification
@pytest.mark.parametrize("kappa", [1.0, 1e3, 1e6, 1e10])
def test_zolotarev_inv_sqrt_accuracy(kappa):
    """Zolotarev rational poles approximate x^(-1/2) uniformly to machine precision."""
    sigma, omega = _zolotarev_inv_sqrt(1.0, kappa)
    xs = np.geomspace(1.0, max(kappa, 1.0), 400)
    approx = np.sum(omega[:, None] / (xs[None, :] + sigma[:, None] ** 2), axis=0)
    np.testing.assert_allclose(approx * np.sqrt(xs), 1.0, atol=2e-14, rtol=0)


@pytest.mark.verification
@pytest.mark.parametrize("ns", [8, 19])
def test_third_transpose_across_links(ns):
    """Include a closed chain, open ends and a twisted link with arbitrary flux."""
    sbp = _parallel_stencil(
        ParallelClosure.SBP_4_2,
        block_weights(ParallelClosure.SBP_4_2, ns),
        jnp.array([[0, -1], [1, 0], [2, 1]]),
        jnp.array([[0, 1], [1, 2], [2, -1]]),
    )
    rng = np.random.default_rng(42)
    shape = (2, ns, 3, 2)
    y = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    expected = jax.linear_transpose(lambda x: _third(x, sbp), y)(y)[0]
    np.testing.assert_allclose(jax.jit(_third_transpose)(y, sbp), expected, atol=1e-14)


@pytest.mark.verification
def test_upwind_pair():
    ns = 18
    weights = block_weights(ParallelClosure.SBP_4_2_LINKED, ns)
    norm = np.diag(weights / ns)
    link = jnp.zeros((1, 1), dtype=int)
    sbp = _parallel_stencil(ParallelClosure.SBP_4_2_LINKED, weights / ns, link, link)
    eye = jnp.eye(ns)[:, :, None, None]
    d = np.asarray(_derivative(eye, sbp))[:, :, 0, 0].T
    l3 = np.asarray(_third(eye, sbp))[:, :, 0, 0].T
    r = np.linalg.solve(norm, l3.T @ l3 / 64)
    np.testing.assert_allclose(norm @ (d - r) + (d + r).T @ norm, 0, atol=1e-14)
    assert np.linalg.matrix_rank(d) == ns - 2
    for sign in (-1, 1):
        upwind = sign * d - 0.1 * r
        assert np.linalg.matrix_rank(upwind) == ns - 1
        np.testing.assert_allclose(upwind @ np.ones(ns), 0, atol=1e-13)
    for k in (0, 1, ns // 2):
        v = np.exp(2j * np.pi * k * np.arange(ns) / ns)
        np.testing.assert_allclose(norm @ r @ v, np.sin(np.pi * k / ns) ** 6 * v, atol=1e-14)


def test_upwind_guards():
    with pytest.raises(ValueError, match="sbp_damping"):
        GKParams(sbp_damping="upwind")
    with pytest.raises(ValueError, match="sbp_damping"):
        GKParams(parallel_closure="sbp_4_2", sbp_damping="unknown")

    with pytest.raises(ValueError, match="sbp_damping"):
        GKParams(parallel_closure="sbp_4_1", sbp_damping="upwind")
