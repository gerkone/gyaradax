"""Cross-check the independent collision references and exercise the real operators."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from scripts.validation import landau_reference as ref
from scripts.validation import landau_run as run
from scripts.validation import radial_relaxation as radial
from scripts.validation.streaming_reference import solve


@pytest.mark.parametrize("me", [0.25, 0.04, 0.00027245])
def test_spectral_landau(me):
    k = ref.stiffness(8, me)
    values = np.linalg.eigvalsh(k)
    np.testing.assert_allclose(values[:4], 0, atol=1e-12)
    assert values[4] > 1e-3
    x = ref.launches(8, me)[:, :2]
    expected = ref.rates(me)
    np.testing.assert_allclose((x * (k @ x)).sum(0) / (x * x).sum(0), expected, atol=2e-12)
    # A larger basis must preserve every lower-degree bilinear form.
    idx = np.arange(len(ref.modes(4)))
    select = np.r_[idx, idx + len(k) // 2]
    np.testing.assert_allclose(k[np.ix_(select, select)], ref.stiffness(4, me), atol=2e-12)


@pytest.mark.parametrize("me", [0.25, 0.04, 0.00027245])
def test_landau_flow_and_temperature_exchange(me):
    """Check both physical rates in the actual 32 x 12 slab operator."""
    grid = (32, 12, 3)
    k = run.slab_matrix(grid, run.params(me))
    w = run.velocity(grid)[2]
    h = run.sample_basis(4, grid) @ ref.launches(4, me)[:, :2]
    perturbation = h / np.sqrt(np.tile(w.ravel(), 2))[:, None]
    rates = (perturbation * (k @ perturbation)).sum(0) / (h * h).sum(0)
    np.testing.assert_allclose(rates, ref.rates(me), rtol=0.01, atol=0)


@pytest.mark.parametrize("me", [1., 0.00027245])
def test_landau_species_order(me):
    """The quadrature assignment must follow physical cell size, including ties."""
    grid = (12, 6, 3)
    w = run.velocity(grid)[2]
    p = run.params(me)
    swapped = replace(p, mas=p.mas[::-1], signz=p.signz[::-1], vthrat=p.vthrat[::-1])
    k = run.slab_matrix(grid, swapped)
    idx = np.arange(2 * w.size).reshape(2, -1)[::-1].ravel()
    expected = run.slab_matrix(grid, run.params(me))
    np.testing.assert_allclose(k[np.ix_(idx, idx)], expected, atol=1e-13 * abs(expected).max(), rtol=0)


def test_radial_reference_and_stencil(tmp_path):
    u, trace = radial.radial(512)
    m = radial.moments(u, u**2, trace)
    np.testing.assert_allclose(m[:, 0] / m[0, 0], 1, atol=1e-9, rtol=0)
    assert abs(m[-1, 2] - 1.5) < 0.001
    assert (np.diff(m[:, 2]) < 0).all()
    radial.run(48, 24, 4.5, True, tmp_path)
    data = np.load(tmp_path / "C3_48_24_4.5_1.npz")
    assert data["l1"].max() < 0.025
    assert data["temporal"].max() < 1e-7
    assert abs(data["moments"][:, 2] / data["exact"][:, 2] - 1).max() < 0.01


def test_slab_reduction_and_time_integrator():
    me, grid = 0.25, (12, 6, 3)
    matrix = run.slab_matrix(grid, run.params(me))
    run.check_stage(grid, me, 17, matrix)
    k, adv, initial, diagnostic, _, constraints = run.projected_wave(grid, me, matrix)
    generator = -k - 1j * adv
    np.testing.assert_allclose(constraints @ generator, 0, atol=2e-13)
    observed = np.asarray(run.propagate(generator, initial, diagnostic, 7))
    target = diagnostic @ expm(generator * run.WAVE_TIMES[-1]) @ initial
    np.testing.assert_allclose(observed[-1], target, atol=1e-10, rtol=0)


def test_extended_reference(tmp_path):
    run.reference(tmp_path, 0.25, [8])
    base = run.wave_reference(tmp_path, 0.25, 1.0, 8)
    extended = solve(tmp_path, 0.25, 1.0, 8, 1)
    np.testing.assert_allclose(extended[:2], base[:2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(extended[:, :2], extended[:, 3:5], atol=1e-11)


def test_parity_evolution_matches_full_matrix():
    grid = (12, 6, 3)
    me = 0.04
    _, _, w = run.velocity(grid)
    root = np.sqrt(np.tile(w.ravel(), 2))
    k = run.slab_matrix(grid, run.params(me)) / root[:, None] / root
    h = run.sample_basis(4, grid) @ ref.launches(4, me)
    times = np.array([0.0, 0.02, 1.0])
    _, y, dt = run.parity_evolution(jnp.asarray(k), h, grid, times)
    expected = np.stack([expm(-k * t) @ h for t in times])
    np.testing.assert_allclose(y, expected, atol=1e-12, rtol=0)
    assert np.all(dt[1, 1:] < dt[0, 1:])
    k[0, 0] += 1
    with pytest.raises(ArithmeticError, match="reflection"):
        run.parity_evolution(jnp.asarray(k), h, grid, times)
