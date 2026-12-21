"""CUDA solver operations. Selection uses static metadata, bindings own device arrays."""

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from gyaradax.backends import _sbp
from gyaradax.backends.cuda import bracket, dispatch, fft, general, library, native
from gyaradax.backends.ops import SolverOps, warn_once
from gyaradax.backends.planning import (
    BracketStrategy,
    CollisionStrategy,
    ExecutionPlan,
    FieldStrategy,
    LinearStrategy,
    RKStrategy,
)
from gyaradax.operators import stencils
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.fields import g_to_f, sbp_stage_fields
from gyaradax.operators.sbp_parallel import sbp_moments

log = logging.getLogger(__name__)

# native linear tables use the fixed D1 and D4 stencils
if not set(stencils.PARALLEL_TAPS).issubset(range(2, 7)):
    raise ValueError("CUDA native stencil only sums parallel taps 2 through 6")
if stencils.VPAR_D1[2] != 0.0:
    raise ValueError("CUDA native stencil requires a zero VPAR_D1 centre tap")


@jax.tree_util.register_dataclass
@dataclass(eq=False)
class CUDAOps(SolverOps):
    """CUDA implementation of the solver operations, with fused FFI kernels.

    Custom kernels handle the linear RHS, field moments and nonlinear bracket.
    The bracket uses cuFFT columns and fused cuFFTDx rows. CUDA kernels are not differentiable.
    """

    fused_bracket: bool = field(kw_only=True, default=False, metadata={"static": True})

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
            if pre.collisions.self_stencil is not None:
                terms.append("self-collision RHS")
        if terms:
            size = math.prod(dg.shape) * 16 // devices
            log.debug(
                f"CUDA RK uses separate full-size terms ({size:,} bytes each per device "
                f"before XLA reuse or fusion) including {', '.join(terms)}",
            )
        return plan

    def rk_stage(self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan):
        """Pass the selected bracket directly to the fused RK update."""
        pre = self.pre
        phi, apar, bpar = fields
        bracket_rhs = None
        if plan.bracket.strategy is not BracketStrategy.OFF:
            bracket_rhs = self.nonlinear_term_iii(dg, phi, apar=apar, bpar=bpar, plan=plan.bracket)
        match plan.rk:
            case RKStrategy.SBP:
                return _sbp.volume(
                    dg,
                    fields,
                    moments,
                    params,
                    pre,
                    mixed=True,
                    collision=plan.collisions,
                    mesh=self.mesh,
                    rk=(prev, acc, bracket_rhs, c_acc, c_stage),
                )
            case RKStrategy.NATIVE:
                coll = None
                if plan.collisions is CollisionStrategy.CUDA:
                    f = g_to_f(dg, apar, params, pre)
                    coll = native.collision_rhs(self.mesh, f, params, pre)
                rk = (prev, acc, bracket_rhs, coll, c_acc, c_stage)
                if plan.linear is LinearStrategy.GENERAL:
                    return general.linear_rhs(
                        self.mesh,
                        dg,
                        phi,
                        pre,
                        params,
                        apar,
                        bpar,
                        df_is_g=apar is not None,
                        dproj=general.stage_projection(dg, apar, pre),
                        rk=rk,
                        collisions=plan.collisions is CollisionStrategy.FUSED,
                    )
                return native.electrostatic(
                    self.mesh,
                    dg,
                    phi,
                    pre,
                    params,
                    plan,
                    rk=rk,
                )
            case _:
                raise ValueError(f"Expected a fused RK stage, got {plan.rk}")

    def compute_fields(self, dg, geometry, params, *, strategy=None):
        """Fields ``(phi, apar, bpar)`` from the mixed variable g.

        Kinetic electromagnetic runs, and kinetic electrostatic runs with
        ``fused_linear``, take the velocity moments with the ``field_moments`` kernel;
        other runs use the JAX solve.

        Args:
            dg: Mixed variable g, 5D or 6D.
            geometry: Geometry dict.
            params: Run parameters.

        Returns:
            ``(phi, apar, bpar)``; the EM fields are None when they are off.
        """
        pre = self.pre
        if strategy is None:
            strategy = dispatch.field_strategy(dg, params, pre)
        if strategy is FieldStrategy.SBP:
            return sbp_stage_fields(dg, params, pre)[1]
        if strategy is FieldStrategy.JAX:
            return super().compute_fields(dg, geometry, params)
        apar = None
        if params.physics.nlapar:
            (apar_num,) = native.field_moments(self.mesh, dg, [pre.fields.apar_weight])
            apar = apar_num / pre.fields.apar_diag
        has_bpar = params.physics.nlbpar and pre.fields.bpar_weight is not None
        weights = [pre.fields.phi_weight] + ([pre.fields.bpar_weight] if has_bpar else [])
        g2f = pre.fields.g2f_factor if apar is not None else None
        moments = native.field_moments(self.mesh, dg, weights, g2f=g2f, apar=apar)
        phi = -moments[0] / pre.fields.phi_diag
        bpar = -moments[1] / pre.fields.phi_diag if has_bpar else None
        return phi, apar, bpar

    @staticmethod
    def _dproj_moments(df: jnp.ndarray, pre) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Velocity moments (m0, m1) of f for the conservative dissipation, (nsp, ns, nkx, nky)."""
        axes = (1, 2) if df.ndim == 6 else (0, 1)
        m0 = jnp.sum(pre.native.streaming.projection.dproj_w0 * df, axis=axes)
        m1 = jnp.sum(pre.native.streaming.projection.dproj_w1 * df, axis=axes)
        if df.ndim == 5:
            m0, m1 = m0[None], m1[None]
        return m0, m1

    def linear_stage(self, dg, geometry, params, *, carry=None, plan=None):
        pre = self.pre
        if pre.sbp is None:
            strategy = plan.fields if plan is not None else None
            fields = self.compute_fields(dg, geometry, params, strategy=strategy)
            phi, apar, bpar = fields
            slope = self._native_rhs(
                dg, phi, params, apar, bpar, df_is_g=apar is not None, plan=plan
            )
            return slope, phi, apar, bpar
        moments, fields = sbp_stage_fields(dg, params, pre, carry)
        collision = plan.collisions if plan is not None else dispatch.sbp_collisions(params, pre)
        slope = _sbp.volume(
            dg, fields, moments, params, pre, mixed=True, collision=collision, mesh=self.mesh
        )
        return slope, fields[0], fields[1], fields[2]

    def linear_rhs(self, df, phi, params, apar=None, bpar=None):
        pre = self.pre
        if df.ndim not in (5, 6):
            raise ValueError(f"linear_rhs: expected df with ndim 5 or 6, got {df.ndim}")

        if pre.sbp is not None:
            moments = sbp_moments(df, pre)
            return _sbp.volume(
                df,
                (phi, apar, bpar),
                moments,
                params,
                pre,
                mixed=False,
                collision=dispatch.sbp_collisions(params, pre),
                mesh=self.mesh,
            )

        return self._native_rhs(df, phi, params, apar, bpar, df_is_g=False, plan=None)

    def _native_rhs(self, df, phi, params, apar, bpar, *, df_is_g, plan):
        pre = self.pre
        if plan is None:
            has_em = apar is not None or bpar is not None
            plan = dispatch.resolve(
                df, params, pre, has_em=has_em, devices=dispatch.device_count(df, self.mesh)
            )
        for message in plan.diagnostics:
            warn_once(log, message)
        f_phys = None

        def physical_f():
            return g_to_f(df, apar, params, pre) if df_is_g else df

        dproj = None
        if pre.native.streaming.projection is not None:
            f_phys = physical_f()
            dproj = self._dproj_moments(f_phys, pre)

        match plan.linear:
            case LinearStrategy.DS | LinearStrategy.ES:
                rhs = native.electrostatic(self.mesh, df, phi, pre, params, plan)
            case LinearStrategy.GENERAL:
                rhs = general.linear_rhs(
                    self.mesh,
                    df,
                    phi,
                    pre,
                    params,
                    apar=apar,
                    bpar=bpar,
                    df_is_g=df_is_g,
                    dproj=dproj,
                )
            case _:
                raise ValueError(f"Expected a CUDA stencil, got {plan.linear}")
        collision = plan.collisions
        if plan.linear is LinearStrategy.GENERAL and collision is CollisionStrategy.FUSED:
            collision = CollisionStrategy.CUDA
        if collision in (CollisionStrategy.JAX, CollisionStrategy.CUDA):
            f_phys = physical_f() if f_phys is None else f_phys
            if collision is CollisionStrategy.CUDA:
                rhs = rhs + native.collision_rhs(self.mesh, f_phys, params, pre)
            else:
                rhs = rhs + collision_term(f_phys, params, pre.collisions, self.mesh)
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
