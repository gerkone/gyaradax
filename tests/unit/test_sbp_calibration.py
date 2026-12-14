"""Small synthetic checks for the kinetic refinement study. No archive required."""

import jax.numpy as jnp
import numpy as np

from verification.sbp_calibration import (
    fit,
    fit_windows,
    project,
    smooth_seed,
    smooth_state,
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
