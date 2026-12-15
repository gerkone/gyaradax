import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from verification import landau
from workflows.collisions import landau_run as run
from workflows.collisions import radial_relaxation as radial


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
    matrix = landau.slab_matrix(grid, landau.params(me))
    run.check_stage(grid, me, 17, matrix)
    k, adv, initial, diagnostic, _, constraints = run.projected_wave(grid, me, matrix)
    generator = -k - 1j * adv
    np.testing.assert_allclose(constraints @ generator, 0, atol=2e-13)
    observed = np.asarray(run.propagate(generator, initial, diagnostic, 7))
    target = diagnostic @ expm(generator * run.WAVE_TIMES[-1]) @ initial
    np.testing.assert_allclose(observed[-1], target, atol=1e-10, rtol=0)


def test_parity_evolution_matches_full_matrix():
    grid = (12, 6, 3)
    me = 0.04
    _, _, w = landau.velocity(grid)
    root = np.sqrt(np.tile(w.ravel(), 2))
    k = landau.slab_matrix(grid, landau.params(me)) / root[:, None] / root
    h = landau.sample_basis(4, grid) @ run.launches(4, me)
    times = np.array([0.0, 0.02, 1.0])
    _, y, dt = run.parity_evolution(jnp.asarray(k), h, grid, times)
    expected = np.stack([expm(-k * t) @ h for t in times])
    np.testing.assert_allclose(y, expected, atol=1e-12, rtol=0)
    assert np.all(dt[1, 1:] < dt[0, 1:])
    k[0, 0] += 1
    with pytest.raises(ArithmeticError, match="reflection"):
        run.parity_evolution(jnp.asarray(k), h, grid, times)
