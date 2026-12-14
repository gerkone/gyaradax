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

Moments = tuple[Array, Array, Array | None]
StageCarry = tuple[Moments, Array | None] | None


class StageFields(NamedTuple):
    """Fields used by the nonlinear CFL estimate at a single stage."""

    phi: Array
    apar: Array | None


class StageResult(NamedTuple):
    """Outgoing buffers and incoming fields. SBP defers the first accumulator."""

    accumulator: Array | None
    stage: Array | None
    carry: StageCarry
    fields: StageFields


class RKResult(NamedTuple):
    df: Array
    carry: StageCarry
    fields: tuple[StageFields, StageFields, StageFields, StageFields]


def stage_carry(df: Array, params: GKParams, pre: GKPre) -> StageCarry:
    return sbp_carry(df, params, pre) if pre.sbp is not None else None


@dataclass(frozen=True, slots=True)
class _Stages:
    geometry: dict[str, Array]
    params: GKParams
    pre: GKPre
    ops: SolverOps
    plan: ExecutionPlan

    def explicit(self, dg, acc, carry, c_acc, c_stage, prev) -> StageResult:
        slope, phi, apar, bpar = self.ops.linear_stage(
            dg, self.geometry, self.params, self.pre, carry=carry, plan=self.plan
        )
        if self.params.non_linear:
            slope = slope + self.ops.nonlinear_term_iii(
                dg, phi, self.geometry, apar=apar, bpar=bpar, plan=self.plan.bracket
            )
        fields = StageFields(phi, apar)
        if prev is None:
            return StageResult(acc + c_acc * slope, None, None, fields)

        stage = prev + c_stage * slope
        # Expose the producer to both reductions before the stage barrier.
        sums = stage_carry(stage, self.params, self.pre)
        acc, stage, sums = jax.lax.optimization_barrier((acc + c_acc * slope, stage, sums))
        return StageResult(acc, stage, sums, fields)

    def fused(self, dg, acc, carry, c_acc, c_stage, prev) -> StageResult:
        if carry is None:
            moments = None
            fields = self.ops.compute_fields(
                dg, self.geometry, self.params, self.pre, strategy=self.plan.fields
            )
        else:
            moments, fields = sbp_stage_fields(dg, self.params, self.pre, carry)
        acc, stage, sums = self.ops.rk_stage(
            dg, fields, self.params, self.pre, prev, acc, c_acc, c_stage, moments, plan=self.plan
        )
        return StageResult(acc, stage, sums, StageFields(fields[0], fields[1]))


def run_stages(
    df: Array,
    geometry: dict[str, Array],
    params: GKParams,
    pre: GKPre,
    ops: SolverOps,
    dt: Array,
    carry: StageCarry,
    plan: ExecutionPlan,
) -> RKResult:
    """Trace one RK4 schedule, keeping the initial distribution aliased throughout."""
    stages = _Stages(geometry, params, pre, ops, plan)
    dt6 = dt / 6.0
    dt3 = dt / 3.0
    match plan.rk:
        case RKStrategy.EXPLICIT:
            update, initial, weight = stages.explicit, df, dt6
        case RKStrategy.NATIVE:
            update, initial, weight = stages.fused, df, dt6
        case RKStrategy.SBP:
            # Recover the first increment from the half-step at stage two.
            update, initial, weight = stages.fused, None, None
        case _:
            raise ValueError(f"Unknown RK strategy {plan.rk!r}")

    a = update(df, initial, carry, weight, 0.5 * dt, df)
    b = update(a.stage, a.accumulator, a.carry, dt3, 0.5 * dt, df)
    c = update(b.stage, b.accumulator, b.carry, dt3, dt, df)
    d = update(c.stage, c.accumulator, c.carry, dt6, 0.0, None)
    assert d.accumulator is not None
    return RKResult(d.accumulator, d.carry, (a.fields, b.fields, c.fields, d.fields))
