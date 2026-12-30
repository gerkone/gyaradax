"""Static CUDA selection from shapes, precomputed features and run options."""

import math

from gyaradax.backends.cuda import library
from gyaradax.backends.planning import (
    BracketPlan,
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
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


def _ds_ineligible(df, pre, has_em, devices) -> str | None:
    """Limits of the double-single stencil, which has no electromagnetic or projected terms."""
    if pre.ds is None:
        return "missing double-single tables"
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


def volume_collisions(params, pre) -> CollisionStrategy:
    execution = params.execution
    if not collisions_on(params, pre):
        return CollisionStrategy.OFF
    if not execution.fused_linear:
        return CollisionStrategy.JAX
    # the fused sweep can only read local velocity neighbours
    if execution.n_gpus_vp > 1 or execution.n_gpus_mu > 1:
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
    """Select the velocity sweep, or the double-single stencil where it is requested and valid.

    Direct RHS calls supply the actual EM inputs, RK supplies configured fields.
    """
    execution = params.execution
    parallel = params.numerics.parallel
    diagnostics = ()
    if execution.linear_arith is LinearArithmetic.DS:
        reason = _ds_ineligible(df, pre, has_em, devices)
        if reason is None:
            fused = execution.fused_linear
            coll = CollisionStrategy.OFF
            if collisions_on(params, pre):
                physics = params.physics
                conserve = physics.coll_mom_conservation or physics.coll_ene_conservation
                local = CollisionStrategy.CUDA if conserve else CollisionStrategy.FUSED
                coll = local if fused else CollisionStrategy.JAX
            rk = RKStrategy.DS if fused else RKStrategy.EXPLICIT
            return ExecutionPlan(rk, LinearStrategy.DS, coll, bracket, parallel, execution)
        diagnostics = (f"linear_arith='ds' falls back to fp64: {reason}",)

    if pre.sbp is not None and pre.sbp.projected is not None:
        diagnostics += ("Projected curvature uses explicit row weights on regular modes.",)
    coll = volume_collisions(params, pre)
    return ExecutionPlan(
        RKStrategy.VOLUME, LinearStrategy.VOLUME, coll, bracket, parallel, execution, diagnostics
    )
