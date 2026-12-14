"""Small synthetic checks for the kinetic refinement study. No archive required."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.solver.krylov import slice_ky_geometry
from scripts.validation.sbp_slab import evolve
from scripts.validation.sbp_calibration import (
    central_chain,
    dual,
    fit,
    fit_windows,
    gram_by_ky,
    measures,
    potential_errors,
    project,
    rhs,
    smooth_seed,
    smooth_state,
    spectrum_energy,
    work,
)


def test_transfer_across_links():
    # Three blocks in a ring. The middle harmonic is discontinuous if each
    # block is interpolated as an independent periodic function.
    g = {"ixminus": jnp.array([[2], [0], [1]]), "ixplus": jnp.array([[1], [2], [0]])}

    def waves(n):
        pos = ((jnp.arange(n)[:, None] + 0.5) / n + jnp.arange(3)) / 3
        return jnp.exp(2j * jnp.pi * jnp.array([0, 5, 21])[:, None, None] * pos)[..., None]

    for src, dst in [(18, 36), (72, 18)]:
        np.testing.assert_allclose(project(waves(src), dst, g), waves(dst), atol=3e-14)
    ends = {k: -jnp.ones_like(v) for k, v in g.items()}
    np.testing.assert_allclose(project(waves(18)[:1], 72, ends), 1.0, atol=3e-14)


def test_tendency_fit():
    assert fit([2, 4, 8])["d"] == 2
    assert fit([2, -4, 8])["d"] == 0
    assert fit([2, 0, 8])["remaining"] == 1
    assert fit([0, 0, 8])["d"] is None
    rows = [{"gram": [1, 1, 1]}, {"gram": [10000, -10000, 10000]}]
    assert fit_windows(rows)["d"] == 0
    assert fit_windows([{"gram": [1, 0, 0]}])["d"] is None


def test_smooth_start():
    s = (jnp.arange(18) + 0.5) / 18 - 0.5
    seed = jnp.array([[[1j, 2.0]]])
    x = smooth_state(seed, s)
    np.testing.assert_allclose(smooth_seed(x, s), seed, atol=2e-15)
    np.testing.assert_allclose(jnp.fft.fft(x, axis=0)[3:-2], 0, atol=5e-15)


@pytest.mark.parametrize("damping", ["curvature", "upwind"])
def test_restricted_chain_and_metric(damping):
    p = GKParams(
        sbp_damping=damping,
        parallel_closure="sbp_4_2_linked",
        adiabatic_electrons=False,
        mas=jnp.array([1.0, 0.04]),
        signz=jnp.array([1.0, -1.0]),
        vthrat=jnp.array([1.0, 5.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rlt=jnp.ones(2),
        rln=jnp.ones(2),
        mixed_precision=False,
        disp_par=0.0,
        backend="jax",
        non_linear=False,
    )
    g = compute_geometry(
        q=1.5, shat=0.35, eps=0.12, ns=8, nkx=9, nky=3, nvpar=4, nmu=3, ikxspace=2, krhomax=1.0
    )
    g = species_geometry(g, p)
    full = stage_coefficients(g, p)
    chain, ix = central_chain(slice_ky_geometry(g, 1))
    pre = stage_coefficients(chain, p)
    rng = np.random.default_rng(42)
    u = jnp.asarray(rng.normal(size=np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)), dtype=jnp.complex128)
    box = jnp.zeros(np.broadcast_shapes(full.species.fmaxwl.shape, full.species.bessel.shape), dtype=u.dtype).at[..., ix, 1].set(u[..., 0])
    r = rhs(u, chain, p, pre)
    np.testing.assert_allclose(rhs(box, g, p, full)[..., ix, 1], r[..., 0], atol=2e-12)
    b = rhs(u, chain, replace(p, disp_par=1.0), pre) - r
    terms = gram_by_ky(b, 0.3 * b, chain, p, pre)[0]
    assert fit(terms)["d"] == pytest.approx(0.3)
    h, _ = dual(u, chain, p, pre)
    np.testing.assert_allclose(
        jnp.vdot(h, b).real, work(u, chain, p, pre)["unit_filter"], rtol=1e-12
    )
    energy = spectrum_energy(box, g, p, full)
    np.testing.assert_allclose(energy.sum() * 2, measures(box, g, p, full)[0], rtol=2e-13)
    np.testing.assert_allclose(energy[0], 0.0)
    both = box.at[..., 0, 0].set(u[..., 0, 0])
    np.testing.assert_allclose(potential_errors(2 * both, both, (g, p, full)), [1, 1])
    energies = gram_by_ky(both, both, g, p, full)[:, 0]
    np.testing.assert_allclose(energies.sum(), measures(both, g, p, full)[0])
    np.testing.assert_allclose(energies[1], 2 * energy.sum())
    assert float(measures(u, chain, p, pre)[0]) > 0
    dt = 1.0e-8
    v = evolve(u, chain, p, pre, dt, 1)
    np.testing.assert_allclose((v - u) / dt, r, atol=1.0e-4, rtol=1.0e-5)


def test_nonlinear_transfer():
    from scripts.validation.sbp_transfer import bands, bracket, cosine_basis, cosine_work, power

    p = GKParams(
        parallel_closure="sbp_4_2_linked", adiabatic_electrons=False,
        mas=jnp.array([1.0, 0.04]), signz=jnp.array([1.0, -1.0]),
        vthrat=jnp.array([1.0, 5.0]), de=jnp.ones(2), tmp=jnp.ones(2),
        rlt=jnp.ones(2), rln=jnp.ones(2), mixed_precision=False,
        disp_par=0.0, backend="jax", non_linear=True, fused_bracket=False,
    )
    g = compute_geometry(
        q=1.5, shat=0.35, eps=0.12, ns=12, nkx=9, nky=3, nvpar=4, nmu=3, ikxspace=2, krhomax=1.0
    )
    g = species_geometry(g, p)
    pre = stage_coefficients(g, p)
    block = g, p, pre
    rng = np.random.default_rng(42)
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    u = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    u = u.at[..., 0].set(0)  # real zonal plane
    v = bracket(u, *block)
    e, t = bands(u, v, *block)
    basis = cosine_basis(pre.sbp.norm)
    ce, ct = cosine_work(u, v, basis, *block)
    np.testing.assert_allclose(ce.sum(), e.sum(), rtol=2e-13)
    np.testing.assert_allclose(basis @ basis.T, np.eye(12), atol=1e-14)
    for rates in (t, ct):
        scale = np.abs(rates).sum()
        assert scale > 0
        assert abs(rates.sum()) < 1e-12 * scale
        assert abs(power(u, v, *block)) < 1e-12 * scale
    # Exact centred difference of a quadratic for a general direction.
    # balance the quadratic terms before subtracting the two spectra
    a = u + v * jnp.sqrt(power(u, u, *block) / power(v, v, *block))
    expected = (spectrum_energy(u + a, *block) - spectrum_energy(u - a, *block)) / 2
    np.testing.assert_allclose(bands(u, a, *block)[1], expected, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(cosine_work(u, a, basis, *block)[1].sum(), power(u, a, *block))


def test_periodic_upwind_loss():
    from scripts.validation.sbp_upwind import periodic

    loss = periodic(18)
    assert 0 < loss["smooth"] < loss["extra"]
