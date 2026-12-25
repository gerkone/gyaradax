"""Static RK4 stage selection and running-sum updates."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
from jax import Array

from gyaradax.backends.ops import SolverOps
from gyaradax.backends.planning import ExecutionPlan, RKStrategy
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre
from gyaradax.operators.fields import sbp_carry, sbp_stage_fields
from gyaradax.solver import stability

Moments = tuple[Array, Array, Array | None, Array | None]
StageCarry = tuple[Moments, Array | None] | None


class StageFields(NamedTuple):
    """Fields solved from a stage."""

    phi: Array
    apar: Array | None
    bpar: Array | None


class StageMeasure(NamedTuple):
    """Quadrature requested from the third RK producer and the fields needed for D1."""

    metric: stability.Metric
    second_fields: StageFields


class StageResult(NamedTuple):
    """Outgoing buffers. SBP defers the first accumulator."""

    accumulator: Array | None
    stage: Array | None
    carry: StageCarry
    measurement: tuple[Array, tuple[Array, ...]] | None = None


class LastStage(NamedTuple):
    """Inputs of the fourth stage, which does not read the initial distribution.

    Attributes:
        df: Fourth stage state.
        accumulator: Running sum of the first three slopes.
        moments: SBP moments of ``df``, or None.
        fields: Fields of the four stage states.
        sums: Quadratic forms of the first three slopes, or None without a metric.
    """

    df: Array
    accumulator: Array
    moments: Moments | None
    fields: tuple[StageFields, StageFields, StageFields, StageFields]
    sums: stability.StageSums | None


class RKResult(NamedTuple):
    df: Array
    carry: StageCarry
    fields: tuple[StageFields, StageFields, StageFields, StageFields]
    sums: stability.StageSums | None = None


def stage_carry(df: Array, params: GKParams, pre: GKPre) -> StageCarry:
    return sbp_carry(df, params, pre) if pre.sbp is not None else None


@dataclass(frozen=True, slots=True)
class _Stages:
    geometry: dict[str, Array]
    params: GKParams
    ops: SolverOps
    plan: ExecutionPlan

    def solve(self, dg, carry) -> tuple[Moments | None, StageFields]:
        if carry is None:
            fields = self.ops.compute_fields(
                dg, self.geometry, self.params, strategy=self.plan.fields
            )
            return None, StageFields(*fields)
        moments, fields = sbp_stage_fields(dg, self.params, self.ops.pre, carry)
        return moments, StageFields(*fields)

    def update(self, dg, acc, solved, c_acc, c_stage, prev, *, measure=None) -> StageResult:
        step = self.explicit if self.plan.rk is RKStrategy.EXPLICIT else self.fused
        return step(dg, acc, solved, c_acc, c_stage, prev, measure=measure)

    def explicit(self, dg, acc, solved, c_acc, c_stage, prev, *, measure=None) -> StageResult:
        slope, phi, apar, bpar = self.ops.linear_stage(
            dg, self.geometry, self.params, solved=solved, plan=self.plan
        )
        if self.params.physics.non_linear:
            # free the linear work arrays before the bracket
            slope, dg = jax.lax.optimization_barrier((slope, dg))
            slope = slope + self.ops.nonlinear_term_iii(
                dg, phi, apar=apar, bpar=bpar, plan=self.plan.bracket
            )
        if prev is None:
            return StageResult(acc + c_acc * slope, None, None)

        stage = prev + c_stage * slope
        # shared producer for both reductions before the stage barrier
        sums = stage_carry(stage, self.params, self.ops.pre)
        return StageResult(*jax.lax.optimization_barrier((acc + c_acc * slope, stage, sums)))

    def fused(self, dg, acc, solved, c_acc, c_stage, prev, *, measure=None) -> StageResult:
        moments, fields = solved
        return StageResult(
            *self.ops.rk_stage(
                dg,
                fields,
                self.params,
                prev,
                acc,
                c_acc,
                c_stage,
                moments,
                plan=self.plan,
                measure=measure,
            )
        )


def first_stages(
    df: Array,
    geometry: dict[str, Array],
    params: GKParams,
    ops: SolverOps,
    dt: Array,
    carry: StageCarry,
    plan: ExecutionPlan,
    metric: stability.Metric | None = None,
) -> LastStage:
    """Advance to the fourth stage state, keeping the initial distribution aliased throughout.

    With a free-energy ``metric`` the result carries the sums that measure the mode rates.
    """
    stages = _Stages(geometry, params, ops, plan)
    # SBP recovers the first increment from the stage-two half-step
    initial, weight = (None, None) if plan.rk is RKStrategy.SBP else (df, dt / 6.0)
    fused = metric is not None and plan.rk is RKStrategy.SBP

    first = stages.solve(df, carry)
    a = stages.update(df, initial, first, weight, 0.5 * dt, df)
    second = stages.solve(a.stage, a.carry)
    b = stages.update(a.stage, a.accumulator, second, dt / 3.0, 0.5 * dt, df)
    third = stages.solve(b.stage, b.carry)
    measure = StageMeasure(metric, second[1]) if fused else None
    c = stages.update(b.stage, b.accumulator, third, dt / 3.0, dt, df, measure=measure)
    sums = None
    if fused:
        assert c.measurement is not None
        sums = stability.producer_sums(*c.measurement)
    elif metric is not None:
        buffers = (df, b.stage, c.stage, c.accumulator, (first[1], second[1], third[1]))
        sums = stability.curvature_sums(*jax.lax.stop_gradient(buffers), ops.pre, metric)
        # finish the sums while the third stage is live
        sums, c = jax.lax.optimization_barrier((sums, c))
    moments, fourth = stages.solve(c.stage, c.carry)
    fields = (first[1], second[1], third[1], fourth)
    return LastStage(c.stage, c.accumulator, moments, fields, jax.lax.stop_gradient(sums))


def last_stage(
    state: LastStage,
    geometry: dict[str, Array],
    params: GKParams,
    ops: SolverOps,
    dt: Array,
    plan: ExecutionPlan,
) -> tuple[Array, StageCarry]:
    """Finish the step and return its outgoing carry."""
    stages = _Stages(geometry, params, ops, plan)
    solved = state.moments, state.fields[-1]
    end = stages.update(state.df, state.accumulator, solved, dt / 6.0, 0.0, None)
    assert end.accumulator is not None
    return end.accumulator, end.carry


def run_stages(
    df: Array,
    geometry: dict[str, Array],
    params: GKParams,
    ops: SolverOps,
    dt: Array,
    carry: StageCarry,
    plan: ExecutionPlan,
    metric: stability.Metric | None = None,
) -> RKResult:
    """Trace one whole RK4 schedule."""
    state = first_stages(df, geometry, params, ops, dt, carry, plan, metric)
    end, final = last_stage(state, geometry, params, ops, dt, plan)
    return RKResult(end, final, state.fields, state.sums)
