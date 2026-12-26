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
    """Quadrature requested from an RK producer and the fields needed for D1."""

    stage: int
    metric: stability.Metric
    second_fields: StageFields | None = None


class StageResult(NamedTuple):
    """Outgoing buffers and incoming fields. SBP defers the first accumulator."""

    accumulator: Array | None
    stage: Array | None
    carry: StageCarry
    fields: StageFields
    measurement: tuple[Array, tuple[Array, ...]] | None = None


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

    def explicit(self, dg, acc, carry, c_acc, c_stage, prev, *, measure=None) -> StageResult:
        slope, phi, apar, bpar = self.ops.linear_stage(
            dg, self.geometry, self.params, carry=carry, plan=self.plan
        )
        if self.params.physics.non_linear:
            # free the linear work arrays before the bracket
            slope, dg = jax.lax.optimization_barrier((slope, dg))
            slope = slope + self.ops.nonlinear_term_iii(
                dg, phi, apar=apar, bpar=bpar, plan=self.plan.bracket
            )
        fields = StageFields(phi, apar, bpar)
        if prev is None:
            return StageResult(acc + c_acc * slope, None, None, fields)

        stage = prev + c_stage * slope
        # shared producer for both reductions before the stage barrier
        sums = stage_carry(stage, self.params, self.ops.pre)
        acc, stage, sums = jax.lax.optimization_barrier((acc + c_acc * slope, stage, sums))
        return StageResult(acc, stage, sums, fields)

    def fused(self, dg, acc, carry, c_acc, c_stage, prev, *, measure=None) -> StageResult:
        if carry is None:
            moments = None
            fields = self.ops.compute_fields(
                dg, self.geometry, self.params, strategy=self.plan.fields
            )
        else:
            moments, fields = sbp_stage_fields(dg, self.params, self.ops.pre, carry)
        acc, stage, sums, measurement = self.ops.rk_stage(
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
        return StageResult(acc, stage, sums, StageFields(*fields), measurement)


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
    """Trace one RK4 schedule, keeping the initial distribution aliased throughout.

    With a free-energy ``metric`` the result carries the sums that measure the mode rates.
    """
    stages = _Stages(geometry, params, ops, plan)
    dt6 = dt / 6.0
    dt3 = dt / 3.0
    match plan.rk:
        case RKStrategy.EXPLICIT:
            update, initial, weight = stages.explicit, df, dt6
        case RKStrategy.NATIVE:
            update, initial, weight = stages.fused, df, dt6
        case RKStrategy.SBP:
            # recover the first increment from the stage-two half-step
            update, initial, weight = stages.fused, None, None
        case _:
            raise ValueError(f"Unknown RK strategy {plan.rk!r}")

    fused = metric is not None and plan.rk is RKStrategy.SBP

    def measure(stage, second_fields=None):
        return StageMeasure(stage, metric, second_fields) if fused else None

    a = update(df, initial, carry, weight, 0.5 * dt, df, measure=measure(1))
    b = update(a.stage, a.accumulator, a.carry, dt3, 0.5 * dt, df)
    c = update(b.stage, b.accumulator, b.carry, dt3, dt, df, measure=measure(3, b.fields))
    if metric is not None and not fused:
        buffers = (df, b.stage, c.stage, c.accumulator, (a.fields, b.fields, c.fields))
        curvature = stability.curvature_sums(*jax.lax.stop_gradient(buffers), ops.pre, metric)
        # finish the sums while the third stage is live
        curvature, c = jax.lax.optimization_barrier((curvature, c))
    d = update(c.stage, c.accumulator, c.carry, dt6, 0.0, None, measure=measure(4))
    assert d.accumulator is not None
    fields = (a.fields, b.fields, c.fields, d.fields)
    if metric is None:
        return RKResult(d.accumulator, d.carry, fields)
    if fused:
        assert a.measurement is not None and c.measurement is not None and d.measurement is not None
        sums = stability.producer_sums(a.measurement, c.measurement, d.measurement)
    else:
        (blocks, total), moments = curvature
        first, fourth, end = jax.lax.stop_gradient(((df, a.fields), c.stage, d.accumulator))
        last, last_moments = stability.remainder_sums(fourth, end, a.fields, ops.pre, metric)
        drive = stability.drive_power(*first, params, ops.pre, metric)
        sums = stability.StageSums(blocks, total, last, moments, last_moments, drive)
    return RKResult(d.accumulator, d.carry, fields, jax.lax.stop_gradient(sums))
