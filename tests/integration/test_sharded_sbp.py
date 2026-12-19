"""SBP closures on a device mesh against one device.

Needs 2 to 8 devices; on CPU run with
``XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu``.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import sharding
from gyaradax.backends import create_ops
from gyaradax.backends.planning import CollisionStrategy, FieldStrategy, RKStrategy
from gyaradax.core.params import GKParams
from gyaradax.diagnostics.fluxes import state_integrals
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.prepare import _initial_state, gk_init, prepare_solver
from gyaradax.solver.rk4 import gksolve
from tests.support.cases import rel_l2
from tests.support.sharding import all_gather_sizes

pytestmark = pytest.mark.multi_device

COLLISIONS = dict(
    collisions=True,
    coll_freq_override=True,
    coll_freq=0.1,
    coll_en_scatter=True,
    coll_friction=True,
    coll_mom_conservation=True,
    coll_ene_conservation=True,
)


def _params(scheme, origin, model, em, collisions, damping="curvature"):
    p = GKParams(
        parallel_closure=scheme,
        sbp_origin=origin,
        sbp_damping=damping,
        backend="jax",
        tmp_e=1.0,
        disp_vp=0.2,
        disp_par=0.6,
        dt=2e-3,
        naverage=10,
        mixed_precision=False,
        non_linear=True,
        adaptive_dt=False,
    )
    if model == "kinetic":
        ratio = 0.01
        p = replace(
            p,
            adiabatic_electrons=False,
            signz=jnp.array([1.0, -1.0]),
            mas=jnp.array([1.0, ratio]),
            tmp=jnp.ones(2),
            de=jnp.ones(2),
            vthrat=jnp.array([1.0, np.sqrt(1 / ratio)]),
            rln=jnp.ones(2),
            rlt=jnp.full(2, 3.0),
            nlapar=em != "es",
            nlbpar=em == "b",
            beta=0.01,
        )
    if collisions:
        p = replace(p, **COLLISIONS)
    if collisions and model == "adiabatic":
        # landau origin with an adiabatic electron background
        me = 0.000272
        p = replace(
            p,
            coll_bg_mas=(p.mas, me),
            coll_bg_signz=(p.signz, -1.0),
            coll_bg_tmp=(p.tmp, p.tmp_e),
            coll_bg_de=(p.de, p.signz * p.de),
            coll_bg_vthrat=(p.vthrat, np.sqrt(p.tmp_e / me)),
        )
    return p


def _geometry(nmu):
    return compute_geometry(
        q=1.5,
        shat=0.35,
        eps=0.19,
        ns=9,
        nkx=3,
        nky=2,
        nvpar=8,
        nmu=nmu,
        geom_type="circ",
        ikxspace=1,
    )


def _case(*model, nmu=2, **solver):
    geom = _geometry(nmu)
    params = replace(_params(*model), **solver)
    df, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    rng = np.random.default_rng(3)
    noise = rng.normal(size=df.shape) + 1j * rng.normal(size=df.shape)
    df = df + 1e-3 * jnp.broadcast_to(pre.species.fmaxwl, df.shape) * noise
    return df, geom, params, state, pre


def _distribute(df, geom, params, mesh):
    distributed = replace(params, **mesh)
    device_mesh = sharding.build_mesh(distributed.execution)
    df_s = sharding.shard_df(df, device_mesh, sharding.grid_shape_from(distributed, geom))
    return df_s, distributed, linear_precompute(geom, distributed)


def _ids(x):
    return "-".join(map(str, x)) if isinstance(x, tuple) else "x".join(k[7:] for k in x)


CASES = [
    (("sbp_4_2", "frozen", "adiabatic", "es", False), dict(n_gpus_vp=2)),
    (("sbp_4_2", "frozen", "adiabatic", "es", False), dict(n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "adiabatic", "es", True), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "es", True), dict(n_gpus_sp=2)),
    (("sbp_4_2", "constrained", "kinetic", "es", True), dict(n_gpus_vp=2)),
    (("sbp_4_2", "constrained", "kinetic", "es", True), dict(n_gpus_mu=2)),
    (("sbp_4_2", "frozen", "kinetic", "es", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "a", False), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2)),
    (("sbp_4_2", "constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_2_linked", "constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_mu=2)),
    (("sbp_4_2_linked", "frozen", "adiabatic", "es", False, "upwind"), dict(n_gpus_vp=2)),
    (
        ("sbp_4_2_linked", "constrained", "kinetic", "b", True, "upwind"),
        dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2),
    ),
]


@pytest.mark.parametrize("model,mesh", CASES, ids=_ids)
def test_sharded_matches_single_device(model, mesh):
    """Stage rate, three RK4 steps and the CFL limit match one device; no block is gathered."""
    if jax.device_count() < np.prod(list(mesh.values())):
        pytest.skip(f"insufficient devices for {mesh}")
    df, geom, params, state, pre = _case(*model)
    rate = create_ops(pre, params).linear_stage(df, geom, params)[0]
    ref = gksolve(df, geom, params, state, 3, pre=pre)

    df_s, sharded, pre_s = _distribute(df, geom, params, mesh)
    ops = create_ops(pre_s, sharded)
    assert ops.plan(df_s, sharded).fields is FieldStrategy.SBP
    assert (pre_s.origin is not None) == params.constrained_origin
    local = df_s.addressable_shards[0].data.shape
    assert pre_s.sbp.mass.addressable_shards[0].data.shape[:-2] == local[:-2]
    assert pre_s.sbp.inverse_rows.addressable_shards[0].data.shape[-4] == local[-4]
    rate_s = jax.jit(lambda d: ops.linear_stage(d, geom, sharded)[0])(df_s)
    run = jax.jit(lambda d, s, p: gksolve(d, geom, sharded, s, n_steps=3, pre=p))
    out = run(df_s, state, pre_s)

    assert rel_l2(rate_s, rate) < 1e-13
    assert rel_l2(out[0], ref[0]) < 1e-13
    assert rel_l2(out[1][0], ref[1][0]) < 1e-13
    assert abs(float(pre_s.linear_dt_limit) / float(pre.linear_dt_limit) - 1) < 1e-12
    # only the origin plane and the reduced face values are gathered
    plane = df.nbytes // (df.shape[-1] * df.shape[-2])
    compiled = run.lower(df_s, state, pre_s).compile().as_text()
    assert max(all_gather_sizes(compiled), default=0) <= plane


def test_initial_state_and_diagnostics_trace():
    """The initial state and the run diagnostics run as one program, as several processes need."""
    df, geom, params, _, pre = _case("sbp_4_2", "constrained", "kinetic", "b", True)
    ref = _initial_state(df, geom, params, pre)
    diag = state_integrals(ref[0], geom, params, pre)

    df_s, sharded, pre_s = _distribute(df, geom, params, dict(n_gpus_vp=2))
    out = _initial_state(df_s, geom, sharded, pre_s)
    diag_s = jax.jit(lambda d, p: state_integrals(d, geom, sharded, p))(out[0], pre_s)

    assert rel_l2(out[0], ref[0]) < 1e-13
    assert rel_l2(out[1].window_start_amp, ref[1].window_start_amp) < 1e-13
    for a, b in zip(jax.tree.leaves(diag_s), jax.tree.leaves(diag)):
        assert rel_l2(a, b) < 1e-13


CUDA_CASES = [
    (("sbp_4_2", "constrained", "kinetic", "es", True), 2, dict(n_gpus_sp=2)),
    (("sbp_4_2", "constrained", "kinetic", "es", True), 2, dict(n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "b", True), 2, dict(n_gpus_sp=2)),
    (("sbp_4_2", "constrained", "kinetic", "b", True), 4, dict(n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "a", False), 4, dict(n_gpus_mu=2)),
    (("sbp_4_2", "frozen", "adiabatic", "es", False), 2, dict(n_gpus_mu=2)),
    (("sbp_4_2_linked", "constrained", "kinetic", "b", True, "upwind"), 4, dict(n_gpus_sp=2)),
    (("sbp_4_2_linked", "constrained", "kinetic", "b", True, "upwind"), 4, dict(n_gpus_mu=2)),
    (("sbp_4_2_linked", "frozen", "adiabatic", "es", True, "upwind"), 2, dict(n_gpus_mu=2)),
    (("sbp_4_2_linked", "constrained", "kinetic", "a", True), 4, dict(n_gpus_sp=2, n_gpus_mu=2)),
]


@pytest.mark.cuda
@pytest.mark.parametrize(
    "model,nmu,mesh",
    CUDA_CASES,
    ids=lambda x: _ids(x) if isinstance(x, (tuple, dict)) else f"nmu{x}",
)
def test_cuda_sharded_matches_single_device(model, nmu, mesh):
    """Compare local CUDA sweeps with one GPU over a full stage and three steps."""
    if jax.device_count() < np.prod(list(mesh.values())):
        pytest.skip(f"insufficient devices for {mesh}")
    df, geom, params, state, pre = _case(*model, nmu=nmu, backend="cuda", linear_arith="fp64")
    stage = create_ops(pre, params).linear_stage(df, geom, params)
    ref = gksolve(df, geom, params, state, 3, pre=pre)

    df_s, sharded, pre_s = _distribute(df, geom, params, mesh)
    ops = create_ops(pre_s, sharded)
    assert ops.plan(df_s, sharded).rk is RKStrategy.SBP
    stage_s = jax.jit(lambda d: ops.linear_stage(d, geom, sharded))(df_s)
    out = jax.jit(lambda d, s, p: gksolve(d, geom, sharded, s, n_steps=3, pre=p))(
        df_s, state, pre_s
    )

    for a, b in zip(stage_s, stage, strict=True):
        if b is not None:
            assert rel_l2(a, b) < 1e-14
    assert rel_l2(out[0], ref[0]) < 1e-14
    assert rel_l2(out[1][0], ref[1][0]) < 1e-14
    assert out[0].addressable_shards[0].data.shape == df_s.addressable_shards[0].data.shape
    assert abs(float(pre_s.linear_dt_limit) / float(pre.linear_dt_limit) - 1) < 1e-12


@pytest.mark.cuda
def test_cuda_rejects_vpar_split():
    """The CUDA sweep keeps vpar whole and says which splits it supports."""
    _, geom, params, _, _ = _case(
        "sbp_4_2", "constrained", "kinetic", "es", True, backend="cuda", linear_arith="fp64"
    )
    with pytest.raises(NotImplementedError, match="species and mu splits"):
        linear_precompute(geom, replace(params, n_gpus_vp=2))


@pytest.mark.cuda
def test_cuda_rejects_face_rank_beyond_mu_block():
    """A mu split must leave the open-face rank inside each local mu block."""
    _, geom, params, _, pre = _case(
        "sbp_4_2", "constrained", "kinetic", "b", True, backend="cuda", linear_arith="fp64"
    )
    assert pre.sbp.mu_basis.shape[-1] == 2
    with pytest.raises(NotImplementedError, match="open-face rank"):
        linear_precompute(geom, replace(params, n_gpus_mu=2))


@pytest.mark.cuda
@pytest.mark.parametrize("axis", ["sp", "mu"])
def test_cuda_sbp_local_collisions(axis):
    """The fused sweep needs whole mu. A mu split exchanges collision halos."""
    df, geom, params, state, pre = _case(
        "sbp_4_2_linked",
        "frozen",
        "kinetic",
        "a",
        True,
        "upwind",
        nmu=4,
        backend="cuda",
        fused_linear=True,
        coll_mom_conservation=False,
        coll_ene_conservation=False,
    )
    ref = gksolve(df, geom, params, state, 3, pre=pre)
    local, distributed, tables = _distribute(df, geom, params, {f"n_gpus_{axis}": 2})
    plan = create_ops(tables, distributed).plan(local, distributed)
    expected = CollisionStrategy.FUSED if axis == "sp" else CollisionStrategy.CUDA
    assert plan.collisions is expected
    out = gksolve(local, geom, distributed, state, 3, pre=tables)
    assert rel_l2(out[0], ref[0]) < 1e-13
    assert rel_l2(out[1][0], ref[1][0]) < 1e-13


@pytest.mark.cuda
def test_cuda_prepared_sbp_mesh():
    """The mixed-precision RK scan keeps the distribution local on a 2 by 2 mesh."""
    if jax.device_count() < 4:
        pytest.skip("requires four devices")
    geom = _geometry(4)
    params = replace(
        _params("sbp_4_2_linked", "constrained", "kinetic", "b", True, "upwind"),
        backend="cuda",
        mixed_precision=True,
        fused_linear=True,
        coll_mom_conservation=False,
        coll_ene_conservation=False,
    )
    single = prepare_solver(geom, params)
    ref = single.run(single.initialize(), steps=3)
    solver = prepare_solver(geom, replace(params, n_gpus_sp=2, n_gpus_mu=2))
    state = solver.initialize()

    def run(state, ops):
        return replace(solver, ops=ops).run(state, steps=3)

    scan = jax.jit(run).lower(state, solver.ops).compile()
    out = scan(state, solver.ops)
    assert rel_l2(out.state.df, ref.state.df) < 1e-6
    assert rel_l2(out.phi, ref.phi) < 1e-6
    assert out.state.df.addressable_shards[0].data.nbytes == state.df.nbytes // 4
    # the largest gather is at most one rank-two upwind projection
    assert max(all_gather_sizes(scan.as_text()), default=0) <= state.df.nbytes // 2
