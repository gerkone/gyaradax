import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.operators.precompute import (
    build_jind,
    pack_half_spectrum,
    pack_half_spectrum_gather,
)


@pytest.mark.parametrize(
    "nkx,nky,mrad,mphiw3", [(11, 5, 18, 8), (85, 32, 128, 49), (255, 64, 384, 97)]
)
@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
def test_gather_matches_scatter(nkx, nky, mrad, mphiw3, dtype):
    rng = np.random.default_rng(nkx)
    jind = build_jind(nkx, mrad, (nkx - 1) // 2)
    x = jnp.asarray(rng.standard_normal((3, 2, nkx, nky)).astype(dtype))
    ref = pack_half_spectrum(x, jind, mrad, mphiw3)
    out = pack_half_spectrum_gather(x, jind, mrad, mphiw3)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    np.testing.assert_array_equal(out.view(jnp.uint8), ref.view(jnp.uint8))
    vmapped = jax.jit(jax.vmap(lambda y: pack_half_spectrum_gather(y, jind, mrad, mphiw3)))(x)
    np.testing.assert_array_equal(vmapped.view(jnp.uint8), ref.view(jnp.uint8))
