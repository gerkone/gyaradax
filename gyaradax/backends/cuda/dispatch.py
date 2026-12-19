"""Static CUDA selection from shapes, precomputed features and run options."""

import math

from gyaradax.backends.cuda import library
from gyaradax.backends.planning import (
    BracketPlan,
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
    FieldStrategy,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.core.config import LinearArithmetic
from gyaradax.operators.collisions import collisions_on


def rk_aliases(acc_index, g, prev, acc, bracket, collision_rhs=None):
    """RK operands are ordered acc, bracket, [collision_rhs]. Only pointwise reads may alias."""
    aliases = {}
    if prev is not None and acc is not None and acc is not g and acc is not prev:
        aliases[acc_index] = 0
    for index, term in enumerate((bracket, collision_rhs), acc_index + 1):
        if term is not None and term is not g and term is not prev and term is not acc:
            aliases[index] = 1 if prev is not None else 0
            break
    return aliases


def velocity_axes(df) -> tuple[str, ...]:
    return ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")


def device_count(df, mesh) -> int:
    return 1 if mesh is None else math.prod(mesh.shape[a] for a in velocity_axes(df))


def field_strategy(dg, params, pre) -> FieldStrategy:
    if pre.sbp is not None:
        return FieldStrategy.SBP
    if (
        dg.ndim == 6
        and not params.physics.adiabatic_electrons
        and pre.fields.phi_weight is not None
        and (params.physics.nlapar or params.physics.nlbpar or params.execution.fused_linear)
    ):
        return FieldStrategy.MOMENTS
    return FieldStrategy.JAX


def _ineligible(df, pre, has_em, devices) -> str | None:
    """ES and DS share the same stencil and local indexing constraints."""
    if has_em:
        return "electromagnetic runs are not supported"
    if pre.native.streaming.projection is not None:
        return "conservative parallel dissipation is not supported"
    limit = library.sweep_rows()
    if df.shape[-3] > limit:
        return f"needs ns <= {limit} (ns={df.shape[-3]})"
    if math.prod(df.shape) // devices >= 2**31:
        return "grid exceeds 32-bit indexing"
    return None


def sbp_collisions(params, pre) -> CollisionStrategy:
    if not collisions_on(params, pre):
        return CollisionStrategy.OFF
    if (
        not params.execution.fused_linear
        or params.physics.coll_mom_conservation
        or params.physics.coll_ene_conservation
    ):
        return CollisionStrategy.JAX
    # the fused SBP sweep can only read local mu neighbours
    if params.execution.n_gpus_mu > 1:
        return CollisionStrategy.CUDA
    return CollisionStrategy.FUSED


def resolve(
    df,
    params,
    pre,
    *,
    has_em: bool,
    devices: int,
    bracket: BracketPlan = BracketPlan(BracketStrategy.OFF),
) -> ExecutionPlan:
    """Direct RHS calls supply the actual EM inputs, RK supplies configured fields."""
    fields = field_strategy(df, params, pre)
    execution = params.execution
    parallel = params.numerics.parallel
    if fields is FieldStrategy.SBP:
        coll = sbp_collisions(params, pre)
        return ExecutionPlan(
            RKStrategy.SBP, LinearStrategy.SBP, fields, coll, bracket, parallel, execution
        )

    coll = CollisionStrategy.JAX if collisions_on(params, pre) else CollisionStrategy.OFF
    rk, linear = RKStrategy.EXPLICIT, LinearStrategy.GENERAL
    diagnostics = []
    fused = execution.fused_linear
    match execution.linear_arith, fused:
        case LinearArithmetic.FP64, False:
            pass
        case precision, _:
            reason = _ineligible(df, pre, has_em, devices)
            missing_ds = precision is LinearArithmetic.DS and pre.ds is None
            if precision is LinearArithmetic.DS:
                if missing_ds or reason:
                    why = "missing double-single tables" if missing_ds else reason
                    diagnostics.append(f"linear_arith='ds' falls back to fp64: {why}")
                else:
                    linear = LinearStrategy.DS
            if fused and (has_em or pre.native.streaming.projection is not None):
                if devices == 1:
                    rk = RKStrategy.NATIVE
                else:
                    diagnostics.append(
                        "Native RK fusion for electromagnetic fields or conservative parallel "
                        "dissipation requires one device"
                    )
            elif fused and reason:
                diagnostics.append(
                    f"fused_linear falls back to the default linear kernel: {reason}"
                )
            elif fused:
                if linear is not LinearStrategy.DS:
                    linear = LinearStrategy.ES
                if not missing_ds:
                    rk = RKStrategy.NATIVE

    if fused and coll is not CollisionStrategy.OFF:
        conserve = params.physics.coll_mom_conservation or params.physics.coll_ene_conservation
        coll = (
            CollisionStrategy.CUDA
            if conserve or (linear is LinearStrategy.GENERAL and rk is RKStrategy.EXPLICIT)
            else CollisionStrategy.FUSED
        )
    return ExecutionPlan(rk, linear, fields, coll, bracket, parallel, execution, tuple(diagnostics))
