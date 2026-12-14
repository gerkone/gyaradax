"""Numerical parity and communication checks on CPU or GPU meshes."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import HAS_CUDA, config_path, noisy_case, rel_l2  # type: ignore[import-not-found]

from gyaradax import sharding
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.core.params import GKParams, gkparams_from_config
from gyaradax.operators.precompute import linear_precompute
from gyaradax import gk_init, gk_run
from gyaradax import load_config


_GRID = dict(nvpar=8, nmu=4, ns=8, nkx=9, nky=3)
_BACKENDS = [
    "jax",
    pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
]


def _build(kinetic=False, **overrides):
    path = "em/nl_em_apar.yaml" if kinetic else "adiabatic/nonlinear/itg_high_shear.yaml"
    cfg = load_config(config_path(path))
    cfg.grid.update(_GRID)
    params = gkparams_from_config(
        cfg,
        non_linear=True,
        adaptive_dt=False,
        dt=0.002 if kinetic else 0.005,
        mixed_precision=False,
        **overrides,
    )
    df, geometry, state = gk_init(compute_geometry_from_config(cfg), params)
    return df, geometry, params, state


def test_build_mesh_single_device():
    """With all n_gpus_*==1, build_mesh returns None (no-op path)."""
    p = GKParams()
    assert sharding.build_mesh(p) is None


def test_shard_helpers_identity_on_single_device():
    """shard_df / shard_pre pass through unchanged when mesh is None."""
    df, geometry, params, _ = _build()
    pre = linear_precompute(geometry, params)
    mesh = sharding.build_mesh(params)
    assert mesh is None
    # Helpers return the same object (identity) when mesh is None.
    df2 = sharding.shard_df(df, mesh, None)
    pre2 = sharding.shard_pre(pre, mesh, None)
    assert df2 is df
    assert pre2 is pre


def test_grid_shape_inference():
    """grid_shape_from infers axis lengths from geometry / params."""
    df, geometry, params, _ = _build()
    grid = sharding.grid_shape_from(params, geometry)
    assert grid.nvpar == df.shape[0]
    assert grid.nmu == df.shape[1]
    assert grid.ns == df.shape[2]
    assert grid.nkx == df.shape[3]
    assert grid.nky == df.shape[4]
    assert grid.nsp == 1  # adiabatic


@pytest.mark.skipif(jax.device_count() < 2, reason="requires two devices")
def test_distribution_shape_validation():
    mesh = sharding.build_mesh(GKParams(n_gpus_vp=2))
    grid = sharding.GridShape(1, 8, 4, 8, 9, 3)
    for shape in (grid[1:], tuple(grid)):
        df = sharding.shard_df(jnp.zeros(shape), mesh, grid)
        assert df.addressable_shards[0].data.shape[-5] == 4
    for shape in (grid[2:], (2, *grid[1:]), (8, 4, 8, 3, 9)):
        with pytest.raises(ValueError, match="distribution shape"):
            sharding.shard_df(jnp.zeros(shape), mesh, grid)


@pytest.mark.parametrize(
    "kinetic,mesh_axes",
    [
        (False, dict(n_gpus_vp=2)),
        (False, dict(n_gpus_vp=2, n_gpus_mu=2)),
        (True, dict(n_gpus_sp=2)),
    ],
)
def test_sharded_run_matches_single_device(kinetic, mesh_axes):
    """Check existing coefficient placement over 50 kinetic or 100 adiabatic steps."""
    if jax.device_count() < np.prod(list(mesh_axes.values())):
        pytest.skip("insufficient devices for mesh")
    df, geometry, params, state = _build(kinetic)
    pre = linear_precompute(geometry, params)
    steps = 50 if kinetic else 100
    df_ref, phi_ref, flux_ref, _ = gk_run(df, geometry, params, state, n_steps=steps, pre=pre)

    distributed = replace(params, **mesh_axes)
    mesh = sharding.build_mesh(distributed.execution)
    grid = sharding.grid_shape_from(distributed, geometry)
    df_sh, phi_sh, flux_sh, _ = gk_run(
        sharding.shard_df(df, mesh, grid),
        geometry,
        distributed,
        state,
        n_steps=steps,
        pre=sharding.shard_pre(pre, mesh, grid),
    )
    assert rel_l2(df_sh, df_ref) < 1e-8
    assert rel_l2(phi_sh, phi_ref) < 1e-8
    if not kinetic:
        np.testing.assert_allclose(flux_sh, flux_ref, rtol=1e-8, atol=1e-18)


def _all_gather_bytes(compiled_text):
    import re

    nbytes = {"c128": 16, "c64": 8, "f64": 8, "f32": 4}
    total = 0
    for line in compiled_text.splitlines():
        m = re.search(r"= (.*?) all-gather(-start)?\(", line)
        if m:
            dt, shp = re.findall(r"([a-z]+[0-9]*)\[([0-9,]*)\]", m.group(1))[-1]
            total += int(np.prod([int(x) for x in shp.split(",") if x])) * nbytes.get(dt, 8)
    return total


@pytest.mark.skipif(len(jax.devices()) < 2, reason="requires two devices")
def test_vpar_halo_matches_unsharded_stencil():
    from jax.sharding import NamedSharding, PartitionSpec

    mesh = sharding.build_mesh(GKParams(n_gpus_vp=2))
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 16, 4, 3, 5))
    coef = jnp.array([1.0, -8.0, 0.5, 8.0, -1.0])

    def stencil(f, v_axis):
        pad = [(0, 0)] * f.ndim
        pad[v_axis] = (2, 2)
        fp = jnp.pad(f, pad)
        n = f.shape[v_axis]
        return sum(c * jax.lax.slice_in_dim(fp, k, k + n, axis=v_axis) for k, c in enumerate(coef))

    ref = stencil(x, 1)

    def local(f):
        ext = sharding.halo(f, 1, "vp", 2)
        out = sum(
            c * jax.lax.slice_in_dim(ext, k, k + f.shape[1], axis=1) for k, c in enumerate(coef)
        )
        return out

    xs = jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, "vp")))
    out = jax.jit(
        lambda f: sharding.velocity_map(
            local, mesh, (f,), ((None, "vp"),), PartitionSpec(None, "vp")
        )
    )(xs)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ref))


def _assert_sharded_matches_single(df, geometry, params, state, sharded_params):
    """3 steps on the 2-device mesh of ``sharded_params`` match one device and never gather df."""
    from gyaradax.solver.rk4 import gksolve

    ref = gksolve(df, geometry, params, state, n_steps=3, pre=linear_precompute(geometry, params))
    mesh = sharding.build_mesh(sharded_params)
    grid = sharding.grid_shape_from(sharded_params, geometry)
    pre = linear_precompute(geometry, sharded_params)
    df_sharded = sharding.shard_df(df, mesh, grid)
    run = jax.jit(lambda d, s, p: gksolve(d, geometry, sharded_params, s, n_steps=3, pre=p))
    out = run(df_sharded, state, pre)
    compiled = run.lower(df_sharded, state, pre).compile().as_text()
    assert _all_gather_bytes(compiled) < df.nbytes / 100
    assert rel_l2(out[0], ref[0]) < 1e-12
    assert rel_l2(out[1][0], ref[1][0]) < 1e-12


@pytest.mark.skipif(len(jax.devices()) < 2, reason="requires two devices")
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("axis", ["n_gpus_sp", "n_gpus_vp", "n_gpus_mu"])
def test_em_sharded_matches_single_device(backend, axis):
    df, geometry, params, state = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        _GRID,
        dict(nlbpar=True, adaptive_dt=False),
        seed=7,
        backend=backend,
        mixed_precision=False,
    )
    _assert_sharded_matches_single(df, geometry, params, state, replace(params, **{axis: 2}))


@pytest.mark.skipif(len(jax.devices()) < 2, reason="requires two devices")
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("axis", ["n_gpus_vp", "n_gpus_mu"])
@pytest.mark.parametrize("conserve", [False, True])
def test_collisions_sharded_matches_single_device(backend, axis, conserve):
    coll = {
        "backend": backend,
        "collisions": True,
        "coll_freq": 0.05,
        "coll_freq_override": True,
        "coll_mass_conserve": True,
        "coll_mom_conservation": conserve,
        "coll_ene_conservation": conserve,
    }
    df, geometry, params, state = _build(**coll)
    _assert_sharded_matches_single(df, geometry, params, state, replace(params, **{axis: 2}))


@pytest.mark.skipif(len(jax.devices()) < 2, reason="requires two devices")
@pytest.mark.parametrize("arith", ["fp64", "ds"])
@pytest.mark.parametrize("axis", ["n_gpus_sp", "n_gpus_vp", "n_gpus_mu"])
def test_fused_linear_sharded_matches_single_device(arith, axis):
    """Fused RK stage with in-kernel collisions: bitwise on the device blocks, round-off over 3 steps."""
    from gyaradax.backends import create_ops
    from gyaradax.backends.planning import RKStrategy

    if not HAS_CUDA:
        pytest.skip("CUDA not available")
    coll = dict(collisions=True, coll_freq=0.05, coll_freq_override=True, coll_mass_conserve=True)
    df, geometry, params, state = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        _GRID,
        dict(non_linear=False, adaptive_dt=False, fused_linear=True, linear_arith=arith, **coll),
        seed=7,
        backend="cuda",
        mixed_precision=False,
    )
    sharded = replace(params, **{axis: 2})
    mesh = sharding.build_mesh(sharded)
    grid = sharding.grid_shape_from(sharded, geometry)
    pre = linear_precompute(geometry, params)
    phi = df[0, 0, 0] * 0.1

    def stage(ops, d, p):
        plan = ops.plan(d, p, ops.pre)
        assert plan.rk is RKStrategy.NATIVE
        fields = (phi, None, None)
        return ops.rk_stage(d, fields, p, ops.pre, 0.5 * d, d, 0.1, 0.05, None, plan=plan)[:2]

    ref = jax.jit(lambda d: stage(create_ops(pre, params), d, params))(df)
    ops = create_ops(sharding.shard_pre(pre, mesh, grid), sharded)
    out = jax.jit(lambda d: stage(ops, d, sharded))(sharding.shard_df(df, mesh, grid))
    for a, b in zip(out, ref):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    _assert_sharded_matches_single(df, geometry, params, state, sharded)
