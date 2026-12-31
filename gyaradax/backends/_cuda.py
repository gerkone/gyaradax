"""CUDA solver operations. Selection uses static metadata, bindings own device arrays."""

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import jax
import jax.numpy as jnp

from gyaradax.backends import _sbp
from gyaradax.backends.cuda import bracket, dispatch, fft, library, native, sweep
from gyaradax.backends.ops import SolverOps, warn_once
from gyaradax.backends.planning import (
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.fields import stage_carry, stage_fields, stage_moments

log = logging.getLogger(__name__)


@jax.tree_util.register_dataclass
@dataclass(eq=False)
class CUDAOps(SolverOps):
    """CUDA implementation of the solver operations, with fused FFI kernels.

    Custom kernels handle the linear RHS with the moments of the next stage, and the bracket.
    The bracket uses cuFFT columns and fused cuFFTDx rows. CUDA kernels are not differentiable.
    """

    fused_bracket: bool = field(kw_only=True, default=False, metadata={"static": True})
    sbp_tables: _sbp.VolumeTables | None = field(kw_only=True, default=None)

    def __post_init__(self):
        if self.mesh is not None and self.pre.sbp is not None:
            _sbp.check_mesh(self.pre.sbp, self.mesh)
        library.register_ffi()
        self.fused_bracket = self.mixed_precision and self.fused_bracket

    def plan(self, dg, params) -> ExecutionPlan:
        pre = self.pre
        devices = dispatch.device_count(dg, self.mesh)
        selection = bracket.stage_bracket(
            params,
            dg.shape,
            pre,
            fp64=not self.mixed_precision,
            vp_devices=self.mesh.shape["vp"] if self.mesh is not None else 1,
        )
        plan = dispatch.resolve(
            dg,
            params,
            pre,
            has_em=params.physics.nlapar or params.physics.nlbpar,
            devices=devices,
            bracket=selection,
        )
        terms = []
        if plan.rk is RKStrategy.EXPLICIT:
            terms.append("linear RHS")
            if selection.strategy is not BracketStrategy.OFF:
                terms.append("nonlinear bracket")
        if plan.collisions in (CollisionStrategy.CUDA, CollisionStrategy.JAX):
            terms.append("collision RHS")
            if params.physics.nlapar:
                terms.append("physical distribution for collisions")
        if terms:
            size = math.prod(dg.shape) * 16 // devices
            log.debug(
                f"CUDA RK uses separate full-size terms ({size:,} bytes each per device "
                f"before XLA reuse or fusion) including {', '.join(terms)}",
            )
        return plan

    def for_block(self, params, plan: ExecutionPlan) -> "CUDAOps":
        if self.pre.sbp is None:
            return self
        tables = _sbp.prepare_volume(params, self.pre, plan.collisions)
        return replace(self, sbp_tables=tables)

    def rk_stage(
        self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan, measure=None
    ):
        """Pass the selected bracket directly to the fused RK update."""
        pre = self.pre
        phi, apar, bpar = fields
        bracket_rhs = None
        if plan.bracket.strategy is not BracketStrategy.OFF:
            bracket_rhs = self.nonlinear_term_iii(dg, phi, apar=apar, bpar=bpar, plan=plan.bracket)
        match plan.rk:
            case RKStrategy.VOLUME:
                return sweep.volume(
                    dg,
                    fields,
                    moments,
                    params,
                    pre,
                    mixed=True,
                    collision=plan.collisions,
                    sbp_tables=self.sbp_tables,
                    mesh=self.mesh,
                    rk=(prev, acc, bracket_rhs, c_acc, c_stage),
                    measure=measure,
                )
            case RKStrategy.DS:
                coll = None
                if plan.collisions is CollisionStrategy.CUDA:
                    coll = native.collision_rhs(self.mesh, dg, pre, moments[-1])
                rk = (prev, acc, bracket_rhs, coll, c_acc, c_stage)
                total, stage = native.double_single(self.mesh, dg, phi, pre, plan.collisions, rk=rk)
                carry = None if stage is None else stage_carry(stage, params, pre)
                return total, stage, carry, None
            case _:
                raise ValueError(f"Expected a fused RK stage, got {plan.rk}")

    def linear_stage(self, dg, geometry, params, *, solved=None, plan=None):
        moments, fields = solved or stage_fields(dg, params, self.pre)
        slope = self._linear(dg, fields, moments, params, mixed=True, plan=plan)
        return slope, *fields

    def linear_rhs(self, df, phi, params, apar=None, bpar=None):
        if df.ndim not in (5, 6):
            raise ValueError(f"linear_rhs: expected df with ndim 5 or 6, got {df.ndim}")
        moments = stage_moments(df, self.pre)
        return self._linear(df, (phi, apar, bpar), moments, params, mixed=False)

    def _linear(self, df, fields, moments, params, *, mixed, plan=None):
        """Linear rate of the mixed variable, or of physical f with ``mixed`` off."""
        pre = self.pre
        phi, apar, bpar = fields
        if plan is None:
            has_em = apar is not None or bpar is not None
            devices = dispatch.device_count(df, self.mesh)
            plan = dispatch.resolve(df, params, pre, has_em=has_em, devices=devices)
        for message in plan.diagnostics:
            warn_once(log, message)
        if plan.linear is LinearStrategy.VOLUME:
            return sweep.volume(
                df,
                fields,
                moments,
                params,
                pre,
                mixed=mixed,
                collision=plan.collisions,
                mesh=self.mesh,
            )
        rhs = native.double_single(self.mesh, df, phi, pre, plan.collisions)
        match plan.collisions:
            case CollisionStrategy.CUDA:
                rhs = rhs + native.collision_rhs(self.mesh, df, pre, moments[-1])
            case CollisionStrategy.JAX:
                rhs = rhs + collision_term(df, pre.collisions, self.mesh, moments[-1])
        return rhs

    def nonlinear_term_iii(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        *,
        apar: Optional[jnp.ndarray] = None,
        bpar: Optional[jnp.ndarray] = None,
        plan=None,
    ) -> jnp.ndarray:
        """Transform the electrostatic and magnetic potentials once per species, mu and s."""
        return fft.apply(
            self.pre,
            df,
            phi,
            mesh=self.mesh,
            fp64=not self.mixed_precision,
            fused=self.fused_bracket,
            plan=plan,
            apar=apar,
            bpar=bpar,
        )
