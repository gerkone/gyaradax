"""Double-single linear RHS (linear_arith="ds") against the FP64 CUDA kernel."""

import jax
import numpy as np
import pytest

from gyaradax.backends import create_ops
from gyaradax.backends.planning import LinearStrategy, RKStrategy
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.rk4 import gksolve
from tests.support.cases import noisy_case, rel_l2

pytestmark = [pytest.mark.cuda, pytest.mark.slow]

GRID = {"nvpar": 32, "nmu": 8, "ns": 16, "nkx": 85, "nky": 32}

CASES = {
    "adiabatic": ("adiabatic/nonlinear/itg_high_shear.yaml", {}),
    "kinetic": ("kinetic/nonlinear/benchmark.yaml", {}),
    "kinetic_collisions": (
        "kinetic/nonlinear/benchmark.yaml",
        {"collisions": True, "coll_freq": 1e-3},
    ),
}


def _rhs(name, linear_arith, grid):
    cfg_name, overrides = CASES[name]
    df, geometry, params, _ = noisy_case(
        cfg_name,
        grid,
        {**overrides, "linear_arith": linear_arith, "backend": "cuda", "fused_linear": False},
        seed=5,
        parallel_closure="native",
        mixed_precision=False,
    )
    pre = linear_precompute(geometry, params)
    ops = create_ops(pre, params)
    plan = ops.plan(df, params)
    assert plan.linear is (LinearStrategy.DS if linear_arith == "ds" else LinearStrategy.GENERAL)
    phi = df[(0,) * (df.ndim - 3)] * 0.1
    return np.asarray(jax.jit(lambda d: ops.linear_rhs(d, phi, params))(df)), plan


@pytest.mark.parametrize(
    "name, grid",
    [
        *(pytest.param(name, GRID, id=name) for name in CASES),
        pytest.param("kinetic_collisions", {**GRID, "nky": 37}, id="ky-tiles"),
        pytest.param("kinetic_collisions", {**GRID, "nvpar": 36}, id="vpar-tail"),
    ],
)
def test_ds_matches_fp64(name, grid, record_property):
    record_property("requested_plan", {"case": name, "grid": grid, "linear_arith": ["fp64", "ds"]})
    ref, baseline = _rhs(name, "fp64", grid)
    got, plan = _rhs(name, "ds", grid)
    record_property("resolved_plan", {"fp64": str(baseline), "ds": str(plan)})
    assert not np.array_equal(ref, got), "ds path did not run"
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-12
    assert rel_l2(got, ref) < 1e-12


@pytest.mark.parametrize("fused", [False, True], ids=("unfused", "fused"))
def test_ds_vmap_matches_single_calls(fused, record_property):
    record_property("requested_plan", {"linear_arith": "ds", "fused_linear": fused})
    df, geometry, params, state = noisy_case(
        "kinetic/nonlinear/benchmark.yaml",
        GRID,
        {
            "linear_arith": "ds",
            "fused_linear": fused,
            "non_linear": False,
            "adaptive_dt": False,
            "backend": "cuda",
        },
        seed=5,
        parallel_closure="native",
        mixed_precision=False,
    )
    pre = linear_precompute(geometry, params)
    plan = create_ops(pre, params).plan(df, params)
    record_property("resolved_plan", str(plan))
    assert plan.linear is LinearStrategy.DS
    assert plan.rk is (RKStrategy.NATIVE if fused else RKStrategy.EXPLICIT)
    dfs = jax.numpy.stack([df, 0.5 * df[..., ::-1] + 0.1 * df])

    def run(d):
        return gksolve(d, geometry, params, state, 3, pre=pre)[0]

    batched = np.asarray(jax.jit(jax.vmap(run))(dfs))
    single = np.stack([np.asarray(jax.jit(run)(dfs[i])) for i in range(2)])
    assert np.array_equal(batched, single)
