"""Linked SBP on a device mesh against one device.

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
from gyaradax.backends.planning import CollisionStrategy, RKStrategy
from gyaradax.core.params import GKParams
from gyaradax.diagnostics.fluxes import state_integrals
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.prepare import _initial_state, gk_init, prepare_solver
from gyaradax.solver.rk4 import gksolve
from tests.support.cases import rel_l2
from tests.support.sbp import _state
from tests.support.sharding import collective_sizes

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


def _params(origin, model, em, collisions, damping="curvature"):
    p = GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_origin=origin,
        sbp_damping=damping,
        backend="jax",
        tmp_e=1.0,
        disp_vp=0.2,
        sbp_disp=0.6,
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


def _geometry(nmu, nvpar=8, nky=2):
    return compute_geometry(
        q=1.5,
        shat=0.35,
        eps=0.19,
        ns=9,
        nkx=3,
        nky=nky,
        nvpar=nvpar,
        nmu=nmu,
        geom_type="circ",
        ikxspace=1,
    )


def _case(*model, nmu=2, nvpar=8, nky=2, **solver):
    geom = _geometry(nmu, nvpar, nky)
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
    (("frozen", "adiabatic", "es", False), dict(n_gpus_vp=2)),
    (("frozen", "adiabatic", "es", False), dict(n_gpus_mu=2)),
    (("constrained", "adiabatic", "es", True), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("constrained", "kinetic", "es", True), dict(n_gpus_sp=2)),
    (("constrained", "kinetic", "es", True), dict(n_gpus_vp=2)),
    (("constrained", "kinetic", "es", True), dict(n_gpus_mu=2)),
    (("frozen", "kinetic", "es", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
    (("constrained", "kinetic", "a", False), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2)),
    (("constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
    (("constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_mu=2)),
    (("frozen", "adiabatic", "es", False, "upwind"), dict(n_gpus_vp=2)),
    (
        ("constrained", "kinetic", "b", True, "upwind"),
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
    for value, expected in zip(jax.tree.leaves(out[1][1]), jax.tree.leaves(ref[1][1]), strict=True):
        np.testing.assert_allclose(value, expected, rtol=2e-12, atol=1e-15)
    assert abs(float(pre_s.linear_dt_limit) / float(pre.linear_dt_limit) - 1) < 1e-12
    # only the origin plane and the reduced face values are gathered
    plane = df.nbytes // (df.shape[-1] * df.shape[-2])
    compiled = run.lower(df_s, state, pre_s).compile().as_text()
    assert max(collective_sizes(compiled, "all-gather"), default=0) <= plane


@pytest.mark.parametrize("axis", ["sp", "vp"])
def test_sbp_communication_bound(axis):
    """Neither reflected pairs nor a species block may move for moments or fluxes."""
    df, geom, params, _, _ = _case("frozen", "kinetic", "es", False, nvpar=16, nmu=4)
    df, params, pre = _distribute(df, geom, params, {f"n_gpus_{axis}": 2})
    df, state = _initial_state(df, geom, params, pre)
    run = jax.jit(lambda d, s, p: gksolve(d, geom, params, s, n_steps=2, pre=p))
    compiled = run.lower(df, state, pre).compile()
    out, _, history = compiled(df, state, pre)
    # the next block must accept the outputs with the original placement
    compiled(out, history, pre)
    for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(history), strict=True):
        assert x.sharding.is_equivalent_to(y.sharding, x.ndim)
    # the largest message on this grid is a two-plane halo
    limit = 2 * df.nbytes // df.shape[1]
    hlo = compiled.as_text()
    for op in ("collective-permute", "all-to-all", "all-gather", "all-reduce"):
        assert max(collective_sizes(hlo, op), default=0) <= limit, op


@pytest.mark.parametrize(
    "model,backend",
    [("kinetic", "jax"), ("adiabatic", "jax"), pytest.param("kinetic", "cuda", marks=pytest.mark.cuda)],
)
def test_sharded_projected_curvature(model, backend):
    """Compare recomputed CFL, stage and carried RK4 steps across velocity shards."""
    kinetic = model == "kinetic"
    nsp = 2 if kinetic else 1
    vp = 2 if backend == "jax" else 1
    if jax.device_count() < 2 * nsp * vp:
        pytest.skip(f"needs {2 * nsp * vp} devices")
    geom = _geometry(4)
    params = _params("constrained", model, "b" if kinetic else "es", kinetic)
    distributed = replace(params, backend=backend, n_gpus_sp=nsp, n_gpus_mu=2, n_gpus_vp=vp)
    single = prepare_solver(geom, params, curvature_weight=0.2)
    sharded = prepare_solver(geom, distributed, curvature_weight=0.2)
    pre, coeff = single.pre, sharded.pre
    factors = coeff.sbp.projected
    assert factors.profile.addressable_shards[0].data.shape[0] == 8 // vp
    profiles = 1 + int(params.nlapar)
    assert factors.basis.addressable_shards[0].data.shape[:3] == (1, profiles, 2)
    if not kinetic:
        assert factors.surface.is_fully_replicated and factors.surface_root.is_fully_replicated
    np.testing.assert_allclose(coeff.linear_dt_limit, pre.linear_dt_limit, rtol=1e-12)
    df = 1e-4 * _state(pre)
    expected = single.ops.linear_stage(df, single.geometry, params)[0]
    local = sharding.shard_df(df, sharded.ops.mesh, sharded.grid)

    def stage(x, tables):
        return create_ops(tables, distributed).linear_stage(x, sharded.geometry, distributed)[0]

    compiled = jax.jit(stage).lower(local, coeff).compile()
    assert rel_l2(compiled(local, coeff), expected) < 1e-13
    plane = df.nbytes // np.prod(df.shape[-2:])
    assert max(collective_sizes(compiled.as_text(), "all-gather"), default=0) <= plane
    ref = single.run(single.initialize()._replace(df=df), steps=2)
    result = sharded.run(sharded.initialize()._replace(df=local), steps=2)
    assert rel_l2(result.state.df, ref.state.df) < 1e-13
    assert rel_l2(result.phi, ref.phi) < 1e-13


def test_velocity_sharded_stage_gradient():
    """Compare the adjoint of the two-plane halo and local moments with one device."""
    df, geom, params, _, pre = _case("frozen", "kinetic", "es", False)

    def gradient(f, p, coeff):
        ops = create_ops(coeff, p)

        def loss(x):
            rate, phi, _, _ = ops.linear_stage(x, geom, p)
            rhs = rate + ops.nonlinear_term_iii(x, phi)
            return jnp.vdot(rhs, rhs).real

        return jax.jit(jax.grad(loss))(f)

    ref = gradient(df, params, pre)
    actual = gradient(*_distribute(df, geom, params, {"n_gpus_vp": 2}))
    assert rel_l2(actual, ref) < 1e-13


@pytest.mark.parametrize("em", ["es", "b"])
def test_sharded_upwind_modes(em):
    """Transpose the compact projections only, keeping the pole expansion local."""
    if jax.device_count() < 4:
        pytest.skip("needs four devices")
    df, geom, params, _, pre = _case(
        "frozen", "kinetic", em, False, "upwind", nmu=4, nky=4
    )

    def evaluate(x, p, coeff):
        def loss(f, c):
            rhs = create_ops(c, p).linear_stage(f, geom, p)[0]
            return jnp.vdot(rhs, rhs).real, rhs

        run = jax.jit(jax.grad(loss, has_aux=True)).lower(x, coeff).compile()
        return run(x, coeff), run

    ref, _ = evaluate(df, params, pre)
    mesh = {"n_gpus_sp": 2, "n_gpus_mu": 2}
    result, compiled = evaluate(*_distribute(df, geom, params, mesh))
    for value, expected in zip(result, ref, strict=True):
        assert rel_l2(value, expected) < 1e-13
    rank = pre.sbp.volume_basis.shape[2]
    projected = df.nbytes * rank // df.shape[2]
    assert max(collective_sizes(compiled.as_text(), "all-reduce"), default=0) <= projected


def test_initial_state_and_diagnostics_trace():
    """The initial state and the run diagnostics run as one program, as several processes need."""
    df, geom, params, _, pre = _case("constrained", "kinetic", "b", True)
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
    (("constrained", "kinetic", "es", True), 2, {"n_gpus_sp": 2}),
    (("constrained", "kinetic", "es", True), 2, {"n_gpus_mu": 2}),
    (("constrained", "kinetic", "b", True), 2, {"n_gpus_sp": 2}),
    (("constrained", "kinetic", "b", True), 4, {"n_gpus_mu": 2}),
    (("constrained", "kinetic", "a", False), 4, {"n_gpus_mu": 2}),
    (("frozen", "adiabatic", "es", False), 2, {"n_gpus_mu": 2}),
    (("constrained", "kinetic", "b", True, "upwind"), 4, {"n_gpus_sp": 2}),
    (("constrained", "kinetic", "b", True, "upwind"), 4, {"n_gpus_mu": 2}),
    (("frozen", "adiabatic", "es", True, "upwind"), 2, {"n_gpus_mu": 2}),
    (("constrained", "kinetic", "a", True), 4, {"n_gpus_sp": 2, "n_gpus_mu": 2}),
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
    assert ops.plan(df_s, sharded).rk is RKStrategy.VOLUME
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
        "constrained", "kinetic", "es", True, backend="cuda", linear_arith="fp64"
    )
    with pytest.raises(NotImplementedError, match="species and mu splits"):
        linear_precompute(geom, replace(params, n_gpus_vp=2))


@pytest.mark.cuda
def test_cuda_rejects_face_rank_beyond_mu_block():
    """A mu split must leave the open-face rank inside each local mu block."""
    _, geom, params, _, pre = _case(
        "constrained", "kinetic", "b", True, backend="cuda", linear_arith="fp64"
    )
    assert pre.sbp.mu_basis.shape[-1] == 2
    with pytest.raises(NotImplementedError, match="open-face rank"):
        linear_precompute(geom, replace(params, n_gpus_mu=2))


@pytest.mark.cuda
@pytest.mark.parametrize("axis", ["sp", "mu"])
def test_cuda_sbp_local_collisions(axis):
    """The fused sweep needs whole mu. A mu split exchanges collision halos."""
    df, geom, params, state, pre = _case(
        "frozen",
        "kinetic",
        "a",
        True,
        "upwind",
        nmu=4,
        backend="cuda",
        fused_linear=True,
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
@pytest.mark.parametrize("nky", [2, 8])
def test_cuda_prepared_sbp_mesh(nky):
    """Check both whole and tiled upwind solves in the mixed-precision RK scan."""
    if jax.device_count() < 4:
        pytest.skip("requires four devices")
    geom = _geometry(4, nky=nky)
    params = replace(
        _params("constrained", "kinetic", "b", True, "upwind"),
        backend="cuda",
        mixed_precision=True,
        fused_linear=True,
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
    # tiled solves return only the local species of each rank-two projection
    projection = state.df.nbytes // 2
    limit = projection // 2 if nky % 4 == 0 else projection
    assert max(collective_sizes(scan.as_text(), "all-gather"), default=0) <= limit
