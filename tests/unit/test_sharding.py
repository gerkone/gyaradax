"""Mesh construction, placement and shape contracts."""

import jax.numpy as jnp
import pytest

from gyaradax import sharding
from gyaradax.core.params import GKParams


def test_build_mesh_single_device():
    """With all n_gpus_*==1, build_mesh returns None (no-op path)."""
    p = GKParams()
    assert sharding.build_mesh(p) is None


def test_shard_helpers_identity_on_single_device():
    """shard_df / shard_pre pass through unchanged when mesh is None."""
    df, pre = object(), object()
    mesh = sharding.build_mesh(GKParams().execution)
    assert mesh is None
    # Helpers return the same object (identity) when mesh is None.
    df2 = sharding.shard_df(df, mesh, None)
    pre2 = sharding.shard_pre(pre, mesh, None)
    assert df2 is df
    assert pre2 is pre


@pytest.mark.multi_device
def test_distribution_shape_validation():
    mesh = sharding.build_mesh(GKParams(n_gpus_vp=2))
    grid = sharding.GridShape(1, 8, 4, 8, 9, 3)
    for shape in (grid[1:], tuple(grid)):
        df = sharding.shard_df(jnp.zeros(shape), mesh, grid)
        assert df.addressable_shards[0].data.shape[-5] == 4
    for shape in (grid[2:], (2, *grid[1:]), (8, 4, 8, 3, 9)):
        with pytest.raises(ValueError, match="distribution shape"):
            sharding.shard_df(jnp.zeros(shape), mesh, grid)
