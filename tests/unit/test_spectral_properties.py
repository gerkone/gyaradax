"""Generated admissible spectra with an independent Fourier layout oracle."""

import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.diagnostics.diag import term_iii_fft_pack_roundtrip
from gyaradax.operators.precompute import (
    build_jind,
    extended_firstdim_fft_size,
    extended_seconddim_fft_size,
    pack_half_spectrum,
    pack_half_spectrum_gather,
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
    for pack in (pack_half_spectrum, pack_half_spectrum_gather):
        padded = pack(jnp.asarray(modes), indices, mrad, width)
        np.testing.assert_array_equal(padded, expected)
        np.testing.assert_array_equal(unpack_half_spectrum(padded, indices, nky), modes)
    actual = term_iii_fft_pack_roundtrip(jnp.asarray(modes), {"kxrh": kx})
    np.testing.assert_allclose(actual, modes, rtol=2e-14, atol=2e-14)
