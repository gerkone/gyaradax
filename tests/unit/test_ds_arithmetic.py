"""Double-single arithmetic requires native CUDA execution."""

import pytest

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import linear_precompute


def test_ds_rejects_jax_backend():
    geometry = compute_geometry(
        q=1.5, shat=0.35, eps=0.12, ns=8, nkx=1, nky=1, nvpar=4, nmu=2, krhomax=1.0
    )
    with pytest.raises(ValueError, match="linear_arith"):
        linear_precompute(
            geometry, GKParams(backend="jax", parallel_closure="native", linear_arith="ds")
        )
