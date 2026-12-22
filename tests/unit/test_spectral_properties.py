"""Generated admissible spectra with an independent Fourier layout oracle."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.benchmark import _cases
from gyaradax.operators.precompute import (
    build_jind,
    extended_firstdim_fft_size,
    extended_seconddim_fft_size,
    pack_half_spectrum,
    unpack_half_spectrum,
)


@pytest.mark.parametrize("nkx,nky", [(3, 2), (7, 4)], ids=["3x2", "7x4"])
def test_real_spectrum_packing(nkx, nky):
    rng = np.random.default_rng(20261215)
    mrad = extended_seconddim_fft_size(nkx)
    mphi, width = extended_firstdim_fft_size(nky)
    kx = np.arange(nkx) - nkx // 2
    # A real source enforces conjugacy on ky=0, including a real DC coefficient.
    sources = rng.standard_normal((32, mrad, mphi))
    sources[0] = 0
    sources[1] = 1
    modes = np.fft.rfft2(sources)[:, kx, :nky]
    expected = np.zeros((len(sources), mrad, width), dtype=np.complex128)
    expected[:, kx, :nky] = modes
    indices = build_jind(nkx, mrad, nkx // 2)
    padded = pack_half_spectrum(jnp.asarray(modes), indices, mrad, width)
    np.testing.assert_array_equal(padded, expected)
    np.testing.assert_array_equal(unpack_half_spectrum(padded, indices, nky), modes)
    real = jnp.fft.irfft2(padded, s=(mrad, mphi))
    actual = unpack_half_spectrum(jnp.fft.rfft2(real), indices, nky)
    np.testing.assert_allclose(actual, modes, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("mixed", [False, True])
def test_spectrum_benchmark_packs_both_gradients(mixed):
    grid = SimpleNamespace(kx_b=jnp.array([-1.0, 0.0, 1.0]), ky_b=jnp.array([0.0, 2.0]))
    spectral = SimpleNamespace(mrad=8, mphi=6, mphiw3=4, jind=build_jind(3, 8, 1))
    solver = SimpleNamespace(
        ops=None,
        geometry=None,
        params=SimpleNamespace(mixed_precision=mixed),
        pre=SimpleNamespace(grid=grid, spectral=spectral),
    )
    df = jnp.zeros((1, 1, 1, 3, 2), dtype=jnp.complex128)
    df = df.at[..., 2, :].set(jnp.array([2, 2 + 3j]))
    outputs = {
        name: jax.jit(fn)(*args)
        for name, fn, args in _cases(solver, (df, None), "spectrum", steps=1)
    }
    expected = np.zeros((1, 1, 8, 6), dtype=np.complex64 if mixed else np.complex128)
    # The unpaired ky=0 mode is shared between opposite kx rows.
    expected[..., 1, 0], expected[..., -1, 0] = -1, 1
    expected[..., 1, 1] = (2j - 1) * (2 + 3j)
    expected[..., -1, -1] = (-2j + 1) * (2 - 3j)
    np.testing.assert_array_equal(outputs["pack"], expected, strict=True)
    np.testing.assert_array_equal(outputs["unpack"], df[..., 0, :, :])
