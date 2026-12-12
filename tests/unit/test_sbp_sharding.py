"""SBP closures on a device mesh against one device.

Needs 2 to 8 devices; on CPU run with
``XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu``.
"""

import re
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import rel_l2  # type: ignore[import-not-found]

from gyaradax import sharding
from gyaradax.backends import create_ops
from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import linear_precompute
from gyaradax.operators.sbp_parallel import _inverse, _velocity_derivative
from gyaradax.solver.driver import _diagnostics, _initial_state, gk_init
from gyaradax.solver.rk4 import gksolve

COLLISIONS = dict(
    collisions=True,
    coll_freq_override=True,
    coll_freq=0.1,
    coll_en_scatter=True,
    coll_friction=True,
    coll_mom_conservation=True,
    coll_ene_conservation=True,
)


def _params(scheme, origin, model, em, collisions, **mesh):
    p = GKParams(
        parallel_closure=scheme,
        sbp_origin=origin,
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
    return replace(p, **mesh)


def _case(*model):
    geom = compute_geometry(
        q=1.5, shat=0.35, eps=0.19, ns=9, nkx=3, nky=2, nvpar=8, nmu=2, geom_type="circ", ikxspace=1
    )
    params = _params(*model)
    df, geom, state = gk_init(geom, params)
    pre = linear_precompute(geom, params)
    rng = np.random.default_rng(3)
    noise = rng.normal(size=df.shape) + 1j * rng.normal(size=df.shape)
    df = df + 1e-3 * jnp.broadcast_to(pre["fmaxwl"], df.shape) * noise
    return df, geom, params, state, pre


def _all_gather_sizes(compiled):
    nbytes = {"c128": 16, "f64": 8, "c64": 8, "f32": 4}
    sizes = [0]
    for line in compiled.splitlines():
        m = re.search(r"= (.*?) all-gather(-start)?\(", line)
        if m:
            for dt, shape in re.findall(r"([a-z]+[0-9]*)\[([0-9,]*)\]", m.group(1)):
                count = np.prod([int(n) for n in shape.split(",") if n])
                sizes.append(int(count) * nbytes.get(dt, 8))
    return sizes


def _need(n):
    return pytest.mark.skipif(len(jax.devices()) < n, reason=f"requires >= {n} devices")


CASES = [
    (("sbp_4_1", "frozen", "adiabatic", "es", False), dict(n_gpus_vp=2)),
    (("sbp_4_1", "frozen", "adiabatic", "es", False), dict(n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "adiabatic", "es", True), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_1", "constrained", "kinetic", "es", True), dict(n_gpus_sp=2)),
    (("sbp_4_1", "constrained", "kinetic", "es", True), dict(n_gpus_vp=2)),
    (("sbp_4_1", "constrained", "kinetic", "es", True), dict(n_gpus_mu=2)),
    (("sbp_4_2", "frozen", "kinetic", "es", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_2", "constrained", "kinetic", "a", False), dict(n_gpus_vp=2, n_gpus_mu=2)),
    (("sbp_4_1", "constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2)),
    (("sbp_4_1", "constrained", "kinetic", "b", True), dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2)),
]


@pytest.mark.parametrize(
    "model,mesh",
    [pytest.param(c, m, marks=_need(int(np.prod(list(m.values()))))) for c, m in CASES],
    ids=lambda x: "-".join(map(str, x)) if isinstance(x, tuple) else "x".join(k[7:] for k in x),
)
def test_sharded_matches_single_device(model, mesh):
    """Stage rate, three RK4 steps and the CFL limit match one device; no block is gathered."""
    df, geom, params, state, pre = _case(*model)
    rate = create_ops(pre, "jax", mixed_precision=False).linear_stage(df, geom, params, pre)[0]
    ref = gksolve(df, geom, params, state, 3, pre=pre)

    sharded = replace(params, **mesh)
    device_mesh = sharding.build_mesh(sharded)
    grid = sharding.grid_shape_from(sharded, geom)
    pre_s = linear_precompute(geom, sharded)
    df_s = sharding.shard_df(df, device_mesh, grid)
    ops = create_ops(pre_s, "jax", mixed_precision=False, mesh=device_mesh)
    rate_s = jax.jit(lambda d: ops.linear_stage(d, geom, sharded, pre_s)[0])(df_s)
    run = jax.jit(lambda d, s, p: gksolve(d, geom, sharded, s, n_steps=3, pre=p))
    out = run(df_s, state, pre_s)

    assert rel_l2(rate_s, rate) < 1e-13
    assert rel_l2(out[0], ref[0]) < 1e-13
    assert rel_l2(out[1][0], ref[1][0]) < 1e-13
    assert abs(float(pre_s["linear_dt_limit"]) / float(pre["linear_dt_limit"]) - 1) < 1e-12
    # only the origin plane and the reduced face values are gathered
    plane = df.nbytes // (df.shape[-1] * df.shape[-2])
    assert max(_all_gather_sizes(run.lower(df_s, state, pre_s).compile().as_text())) <= plane


@pytest.mark.parametrize(
    "mesh",
    [
        pytest.param(dict(n_gpus_vp=2), marks=_need(2), id="vp"),
        pytest.param(dict(n_gpus_sp=2, n_gpus_vp=2, n_gpus_mu=2), marks=_need(8), id="spxvpxmu"),
    ],
)
def test_sharded_field_remainder_adjoint(mesh):
    """The transposed field remainder (psum and vpar halo) matches one device and is the adjoint."""
    df, geom, params, _, pre = _case("sbp_4_1", "constrained", "kinetic", "b", True)
    sharded = replace(params, **mesh)
    device_mesh = sharding.build_mesh(sharded)
    grid = sharding.grid_shape_from(sharded, geom)
    pre_s = linear_precompute(geom, sharded)
    rng = np.random.default_rng(5)
    y = jnp.asarray(rng.normal(size=df.shape) + 1j * rng.normal(size=df.shape))

    def remainder(h, coeff, m):
        f, psi = _inverse(h, coeff)
        return coeff["sbp"]["field_gradient"] * psi + coeff["utrap"] * _velocity_derivative(
            f, coeff["dvp"], m
        )

    def pair(h, w, coeff, m):
        forward = remainder(h, coeff, m)
        adjoint = jax.linear_transpose(lambda x: remainder(x, coeff, m), h)(w)[0]
        return forward, adjoint

    ref = pair(df, y, pre, None)
    out = jax.jit(lambda h, w, c: pair(h, w, c, device_mesh))(
        sharding.shard_df(df, device_mesh, grid), sharding.shard_df(y, device_mesh, grid), pre_s
    )
    for a, b in zip(out, ref):
        assert rel_l2(a, b) < 1e-13
    forward, adjoint = out
    lhs, rhs = jnp.sum(y * forward), jnp.sum(adjoint * df)
    assert abs(lhs - rhs) < 1e-13 * abs(lhs)


@_need(2)
def test_initial_state_and_diagnostics_trace():
    """The initial state and the run diagnostics run as one program, as several processes need."""
    df, geom, params, _, pre = _case("sbp_4_1", "constrained", "kinetic", "b", True)
    ref = _initial_state(df, geom, params, pre)
    diag = _diagnostics(ref[0], geom, params, pre)

    sharded = replace(params, n_gpus_vp=2)
    device_mesh = sharding.build_mesh(sharded)
    pre_s = linear_precompute(geom, sharded)
    df_s = sharding.shard_df(df, device_mesh, sharding.grid_shape_from(sharded, geom))
    out = _initial_state(df_s, geom, sharded, pre_s)
    diag_s = jax.jit(lambda d, p: _diagnostics(d, geom, sharded, p))(out[0], pre_s)

    assert rel_l2(out[0], ref[0]) < 1e-13
    assert rel_l2(out[1].window_start_amp, ref[1].window_start_amp) < 1e-13
    for a, b in zip(jax.tree.leaves(diag_s), jax.tree.leaves(diag)):
        assert rel_l2(a, b) < 1e-13
