"""Numerical parity and communication checks on CPU or GPU meshes."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import gk_init, gksolve, load_config, sharding
from gyaradax.core.params import GKParams, gkparams_from_config
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.fields import stage_moments
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from tests.support.backends import LINEAR_SOLVERS
from tests.support.cases import config_path, noisy_case, rel_l2
from tests.support.sharding import collective_sizes

_GRID = {"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 9, "nky": 3}


def _build(kinetic=False, backend="jax", **overrides):
    path = "em/nl_em_apar.yaml" if kinetic else "adiabatic/nonlinear/itg_high_shear.yaml"
    cfg = load_config(config_path(path))
    cfg.grid.update(_GRID)
    params = gkparams_from_config(
        cfg,
        backend=backend,
        non_linear=True,
        adaptive_dt=False,
        dt=0.002 if kinetic else 0.005,
        parallel_closure="native",
        mixed_precision=False,
        **overrides,
    )
    df, geometry, state = gk_init(compute_geometry_from_config(cfg), params)
    return df, geometry, params, state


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


@pytest.mark.multi_device
@pytest.mark.parametrize(
    "kinetic,mesh_axes",
    [
        (False, {"n_gpus_vp": 2}),
        (False, {"n_gpus_vp": 2, "n_gpus_mu": 2}),
        (True, {"n_gpus_sp": 2}),
    ],
    ids=["adiabatic-vp", "adiabatic-vp-mu", "kinetic-sp"],
)
def test_sharded_run_matches_single_device(kinetic, mesh_axes):
    """Check existing coefficient placement over 50 kinetic or 100 adiabatic steps."""
    if len(mesh_axes) == 2 and jax.device_count() < 4:
        pytest.skip("insufficient devices for mesh")
    df, geometry, params, state = _build(kinetic)
    pre = linear_precompute(geometry, params)
    steps = 50 if kinetic else 100
    df_ref, (phi_ref, flux_ref), _ = gksolve(df, geometry, params, state, n_steps=steps, pre=pre)

    distributed = replace(params, **mesh_axes)
    mesh = sharding.build_mesh(distributed.execution)
    grid = sharding.grid_shape_from(distributed, geometry)
    df_sh, (phi_sh, flux_sh), _ = gksolve(
        sharding.shard_df(df, mesh, grid),
        geometry,
        distributed,
        state,
        n_steps=steps,
        pre=linear_precompute(geometry, distributed),
    )
    assert rel_l2(df_sh, df_ref) < 1e-8
    assert rel_l2(phi_sh, phi_ref) < 1e-8
    if not kinetic:
        np.testing.assert_allclose(flux_sh, flux_ref, rtol=1e-8, atol=1e-18)


@pytest.mark.multi_device
def test_vpar_halo_matches_unsharded_stencil():
    from jax.sharding import NamedSharding, PartitionSpec

    mesh = sharding.build_mesh(GKParams(n_gpus_vp=2).execution)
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

    ref = gksolve(df, geometry, params, state, n_steps=3, pre=linear_precompute(geometry, params))
    mesh = sharding.build_mesh(sharded_params.execution)
    grid = sharding.grid_shape_from(sharded_params, geometry)
    pre = linear_precompute(geometry, sharded_params)
    df_sharded = sharding.shard_df(df, mesh, grid)
    run = jax.jit(lambda d, s, p: gksolve(d, geometry, sharded_params, s, n_steps=3, pre=p))
    out = run(df_sharded, state, pre)
    compiled = run.lower(df_sharded, state, pre).compile().as_text()
    assert sum(collective_sizes(compiled, "all-gather")) < df.nbytes / 100
    assert rel_l2(out[0], ref[0]) < 1e-12
    assert rel_l2(out[1][0], ref[1][0]) < 1e-12


@pytest.mark.multi_device
@pytest.mark.parametrize("backend", LINEAR_SOLVERS)
@pytest.mark.parametrize("axis", ["n_gpus_sp", "n_gpus_vp", "n_gpus_mu"])
def test_em_sharded_matches_single_device(backend, axis):
    df, geometry, params, state = noisy_case(
        "em/nl_em_waltz_b01.yaml",
        _GRID,
        {"nlbpar": True, "adaptive_dt": False},
        seed=7,
        backend=backend,
        parallel_closure="native",
        mixed_precision=False,
    )
    _assert_sharded_matches_single(df, geometry, params, state, replace(params, **{axis: 2}))


@pytest.mark.multi_device
@pytest.mark.parametrize("backend", LINEAR_SOLVERS)
@pytest.mark.parametrize("axis", ["n_gpus_vp", "n_gpus_mu"])
@pytest.mark.parametrize("conserve", [False, True], ids=("mass", "mass-momentum-energy"))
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


@pytest.mark.multi_device
@pytest.mark.cuda
@pytest.mark.parametrize("arith", ["fp64", "ds"])
@pytest.mark.parametrize("axis", ["n_gpus_sp", "n_gpus_vp", "n_gpus_mu"])
def test_fused_linear_sharded_matches_single_device(arith, axis):
    """Fused RK stage with in-kernel collisions: bitwise on the device blocks, round-off over 3 steps."""
    from gyaradax.backends import create_ops
    from gyaradax.backends.planning import CollisionStrategy, LinearStrategy, RKStrategy

    coll = {
        "collisions": True,
        "coll_freq": 0.05,
        "coll_freq_override": True,
        "coll_mass_conserve": True,
    }
    df, geometry, params, state = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        _GRID,
        dict(non_linear=False, adaptive_dt=False, fused_linear=True, linear_arith=arith, **coll),
        seed=7,
        backend="cuda",
        parallel_closure="native",
        mixed_precision=False,
    )
    sharded = replace(params, **{axis: 2})
    mesh = sharding.build_mesh(sharded.execution)
    grid = sharding.grid_shape_from(sharded, geometry)
    pre = stage_coefficients(geometry, sharded)
    single = create_ops(jax.device_put(pre, df.sharding), params)
    distributed = create_ops(pre, sharded)
    phi = df[0, 0, 0] * 0.1

    def stage(ops, d, p):
        plan = ops.plan(d, p)
        ds = arith == "ds"
        assert plan.rk is (RKStrategy.DS if ds else RKStrategy.VOLUME)
        assert plan.linear is (LinearStrategy.DS if ds else LinearStrategy.VOLUME)
        split = p.n_gpus_vp * p.n_gpus_mu > 1
        separate = split and not ds
        assert plan.collisions is (CollisionStrategy.CUDA if separate else CollisionStrategy.FUSED)
        fields = (phi, None, None)
        moments = stage_moments(d, ops.pre)
        return ops.rk_stage(d, fields, p, 0.5 * d, d, 0.1, 0.05, moments, plan=plan)[:2]

    ref = jax.jit(lambda d: stage(single, d, params))(df)
    out = jax.jit(lambda d: stage(distributed, d, sharded))(sharding.shard_df(df, mesh, grid))
    for a, b in zip(out, ref):
        a, b = np.asarray(a), np.asarray(b)
        # split velocity blocks collide in a separate pass, which rounds differently
        assert np.linalg.norm(a - b) <= (0 if arith == "ds" else 1e-14) * np.linalg.norm(b)
    _assert_sharded_matches_single(df, geometry, params, state, sharded)
