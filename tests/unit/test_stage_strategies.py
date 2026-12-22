"""RK4 schedule, buffer identities, and CFL checks independent of device kernels."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax.backends.planning import (
    BracketPlan,
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
    FieldStrategy,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.core.params import GKParams
from gyaradax.core.state import FieldCoefficients
from gyaradax.solver.cfl import estimate_stage_timestep
from gyaradax.solver.stages import StageFields, run_stages


class _ScalarOps:
    """Apply y' = y and record the interface seen by a fused kernel."""

    def __init__(self, strategy):
        self.execution = ExecutionPlan(
            strategy,
            LinearStrategy.SBP if strategy is RKStrategy.SBP else LinearStrategy.ES,
            FieldStrategy.SBP if strategy is RKStrategy.SBP else FieldStrategy.JAX,
            CollisionStrategy.OFF,
            BracketPlan(BracketStrategy.OFF),
            GKParams().numerics.parallel,
            GKParams().execution,
        )
        self.calls = []

    def linear_stage(self, dg, geometry, params, *, carry, plan):
        return dg, dg, None, None

    def compute_fields(self, dg, geometry, params, *, strategy):
        return dg, None, None

    def rk_stage(self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan):
        assert plan is self.execution
        self.calls.append((prev, acc, c_acc, c_stage, moments))
        if c_acc is not None:
            if acc is None:
                acc = prev + (dg - prev) / 3.0
            acc = acc + c_acc * dg
        stage = prev + c_stage * dg if prev is not None else None
        sums = None
        if moments is not None:
            outgoing = acc if stage is None else stage
            sums = ((outgoing, outgoing, None), None)
        return acc, stage, sums


@pytest.mark.parametrize("strategy", list(RKStrategy))
def test_running_sum_and_buffers(strategy):
    ops = _ScalarOps(strategy)
    df = jnp.ones((1,) * 6)
    dt = jnp.array(0.75)
    sbp = strategy is RKStrategy.SBP
    pre = SimpleNamespace(
        sbp=object() if sbp else None,
        origin=None,
        fields=FieldCoefficients(phi_mu_weight=-df, phi_diag=1.0),
    )
    carry = ((df, df, None), None) if sbp else None
    ops.pre = pre
    result = run_stages(df, {}, GKParams(), ops, dt, carry, ops.execution)
    k1 = df
    k2 = df + 0.5 * dt * k1
    k3 = df + 0.5 * dt * k2
    k4 = df + dt * k3
    expected = df + dt / 6 * k1 + dt / 3 * k2 + dt / 3 * k3 + dt / 6 * k4
    np.testing.assert_array_equal(result.df, expected)
    for field, stage in zip(result.fields, (k1, k2, k3, k4), strict=True):
        np.testing.assert_array_equal(field.phi.squeeze(), stage.squeeze())
        assert field.apar is None

    if strategy is RKStrategy.EXPLICIT:
        assert not ops.calls
        assert result.carry is None
        return

    first, second, third, last = ops.calls
    assert all(call[0] is df for call in (first, second, third))
    assert last[0] is None
    assert [call[3] for call in ops.calls] == [0.375, 0.375, 0.75, 0.0]
    assert [call[2] for call in ops.calls] == [None if sbp else 0.125, 0.25, 0.25, 0.125]
    if sbp:
        assert first[1] is second[1] is None
        assert first[4] is carry[0]
        assert result.carry[0][0] is result.df
    else:
        assert first[1] is df
        assert result.carry is None


def test_explicit_barriers_only_on_intermediate_stages():
    ops = _ScalarOps(RKStrategy.EXPLICIT)
    ops.pre = SimpleNamespace(sbp=None)

    def advance(df, dt):
        return run_stages(
            df, {}, GKParams(), ops, dt, None, ops.execution
        ).df

    graph = jax.make_jaxpr(advance)(1.0, 0.25)
    assert sum(eq.primitive.name == "optimization_barrier" for eq in graph.jaxpr.eqns) == 3


def test_cfl_includes_intermediate_electromagnetic_peak():
    pre = SimpleNamespace(
        spectral=SimpleNamespace(
            mrad=1,
            mphi=4,
            mphiw3=3,
            jind=jnp.array([0]),
            lxinv=1.0,
            lyinv=1.0,
        ),
        grid=SimpleNamespace(
            vpmax=3.0, vthrat_max=2.0, kx_b=jnp.zeros(1), ky_b=jnp.array([0.0, 1.0])
        ),
    )
    # A single ky=1 coefficient has peak real-space gradient 2 after FFT scaling.
    mode = jnp.array([[[0.0, 1.0]]])
    fields = tuple(StageFields(mode * p, mode * a) for p, a in [(1, 0), (3, 0), (2, 2), (1, 1)])
    assert estimate_stage_timestep(fields, pre, GKParams(non_linear=True)) == 1 / 3
    em = GKParams(non_linear=True, nlapar=True, sbp_origin="frozen")
    assert estimate_stage_timestep(fields, pre, em) == 1 / 24
