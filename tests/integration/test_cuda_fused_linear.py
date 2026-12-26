"""Collisions fused into the CUDA sweep against the separate pass: RHS and short trajectories."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.backends.planning import CollisionStrategy, RKStrategy
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import gksolve
from tests.support.cases import noisy_case

pytestmark = [pytest.mark.cuda, pytest.mark.slow]

GRID = {"nvpar": 32, "nmu": 8, "ns": 16, "nkx": 85, "nky": 32}

_LINEAR = {"non_linear": False, "adaptive_dt": False}
_COLLISIONS = {"collisions": True, "coll_freq": 1e-3}
_CONSERVING = {"coll_mom_conservation": True, "coll_ene_conservation": True}

CASES = {
    "adiabatic": ("adiabatic/nonlinear/itg_high_shear.yaml", {**_LINEAR, **_COLLISIONS}),
    "adiabatic_nl": (
        "adiabatic/nonlinear/itg_high_shear.yaml",
        {"non_linear": True, **_COLLISIONS},
    ),
    "kinetic": ("kinetic/nonlinear/benchmark.yaml", {**_LINEAR, **_COLLISIONS}),
    "kinetic_cons": (
        "kinetic/nonlinear/benchmark.yaml",
        {**_LINEAR, **_COLLISIONS, **_CONSERVING},
    ),
}


def _run(name, fused, grid):
    cfg_name, overrides = CASES[name]
    df, geometry, params, state = noisy_case(
        cfg_name,
        grid,
        {**overrides, "fused_linear": fused, "backend": "cuda"},
        seed=7,
        parallel_closure="native",
        mixed_precision=False,
    )
    if grid["ns"] > GRID["ns"]:
        params = replace(params, dt=params.dt * GRID["ns"] / grid["ns"])
    pre = linear_precompute(geometry, params)
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    assert plan.rk is RKStrategy.VOLUME
    assert plan.collisions is (CollisionStrategy.FUSED if fused else CollisionStrategy.JAX)
    phi = df[(0,) * (df.ndim - 3)] * 0.1
    rhs = jax.jit(lambda d: ops.linear_rhs(d, phi, params))(df)
    out, _, _ = jax.jit(lambda d, s: gksolve(d, geometry, params, s, 20, pre=pre))(df, state)
    return np.asarray(rhs), np.asarray(out), plan


@pytest.mark.parametrize(
    "name, grid",
    [
        *(pytest.param(name, GRID, id=name) for name in CASES),
        pytest.param("kinetic", {**GRID, "nky": 64}, id="four-ky-tiles"),
        pytest.param("kinetic", {**GRID, "nky": 37}, id="partial-ky-tile"),
        pytest.param("kinetic", {**GRID, "nvpar": 36}, id="vpar-tail"),
        pytest.param(
            "kinetic",
            {"nvpar": 8, "nmu": 2, "ns": 514, "nkx": 7, "nky": 3},
            id="tall-column",
        ),
        pytest.param(
            "kinetic",
            {"nvpar": 8, "nmu": 2, "ns": 128, "nkx": 11, "nky": 9},
            id="whole-ky-columns",
        ),
    ],
)
def test_fused_collisions_match_separate_pass(name, grid, record_property):
    record_property("requested_plan", {"case": name, "grid": grid, "fused_linear": [False, True]})
    rhs_ref, out_ref, baseline = _run(name, False, grid)
    rhs, out, plan = _run(name, True, grid)
    record_property("resolved_plan", {"default": str(baseline), "fused": str(plan)})
    assert not np.array_equal(rhs, rhs_ref), "fused path did not run"
    assert np.max(np.abs(rhs - rhs_ref)) / np.max(np.abs(rhs_ref)) < 1e-14
    assert np.max(np.abs(out - out_ref)) / np.max(np.abs(out_ref)) < 1e-13


@pytest.mark.parametrize("fused", [False, True], ids=("unfused", "fused"))
def test_vmap_matches_single_calls(fused, record_property):
    record_property("requested_plan", {"fused_linear": fused})
    df, geometry, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        GRID,
        {**CASES["kinetic"][1], "fused_linear": fused, "backend": "cuda"},
        seed=7,
        parallel_closure="native",
        mixed_precision=False,
    )
    pre = linear_precompute(geometry, params)
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    record_property("resolved_plan", str(plan))
    assert plan.rk is RKStrategy.VOLUME
    assert plan.collisions is (CollisionStrategy.FUSED if fused else CollisionStrategy.JAX)
    dfs = jax.numpy.stack([df, 0.5 * df[..., ::-1] + 0.1 * df])
    phis = dfs[:, 0, 0, 0] * 0.1

    def rhs(d, p):
        return ops.linear_rhs(d, p, params)

    batched = np.asarray(jax.jit(jax.vmap(rhs))(dfs, phis))
    single = np.stack([np.asarray(jax.jit(rhs)(dfs[i], phis[i])) for i in range(2)])
    assert np.array_equal(batched, single)
