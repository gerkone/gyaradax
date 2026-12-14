"""Differentiable JAX implementation of the solver operations."""

from functools import reduce
from operator import add

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

import gyaradax.operators.stencils as stencils
import gyaradax.sharding as sharding
from gyaradax.backends.jax.spectral import bracket
from gyaradax.backends.jax.stencils import LinearStencils, StencilTable
from gyaradax.backends.ops import SolverOps, em_chi_correction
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
from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GridCoefficients, SpeciesCoefficients, StreamingTables
from gyaradax.operators.collisions import collision_term, collisions_on
from gyaradax.operators.fields import g_to_f, sbp_stage_fields
from gyaradax.operators.sbp_origin import origin_rate
from gyaradax.operators.sbp_parallel import sbp_moments, sbp_parallel_rhs


@jax.tree_util.register_pytree_node_class
class JAXOps(LinearStencils, SolverOps):
    """Pure JAX implementation of the solver operations; differentiable.

    The bracket uses R2C FFTs, or Z2Z with ``use_z2z``, in FP32 with
    ``mixed_precision``. Kinetic runs vmap the linear RHS and the bracket over
    species; large grids loop over species and vpar chunks in the bracket.
    """

    def __init__(self, pre: GKPre, use_z2z: bool = False, mixed_precision: bool = True, mesh=None):
        if mesh is not None and pre.sbp is not None:
            raise NotImplementedError("SBP parallel closure does not support a multi-GPU mesh")
        super().__init__(pre, use_z2z, mixed_precision, mesh)

    def plan(self, dg, params: GKParams, pre: GKPre) -> ExecutionPlan:
        diagnostics = []
        if params.execution.linear_arith is LinearArithmetic.DS:
            diagnostics.append("Double-single arithmetic requires CUDA. JAX uses FP64.")
        if params.execution.fused_linear:
            diagnostics.append("Fused linear kernels require CUDA. JAX uses explicit stages.")
        return ExecutionPlan(
            execution=params.execution,
            parallel=params.numerics.parallel,
            diagnostics=tuple(diagnostics),
            rk=RKStrategy.EXPLICIT,
            linear=LinearStrategy.JAX,
            fields=FieldStrategy.SBP if pre.sbp is not None else FieldStrategy.JAX,
            collisions=CollisionStrategy.JAX
            if collisions_on(params, pre)
            else CollisionStrategy.OFF,
            bracket=(
                BracketPlan(BracketStrategy.JAX, pre.spectral.mrad, pre.spectral.mphi)
                if params.non_linear
                else BracketPlan(BracketStrategy.OFF)
            ),
        )

    def nonlinear_term_iii(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: dict[str, jnp.ndarray],
        *,
        efun_sign: float = 1.0,
        fft_prefactor: complex = 1.0 + 0.0j,
        exclude_zero_mode: bool = True,
        bessel: jnp.ndarray | None = None,
        chi_correction: jnp.ndarray | None = None,
        apar: jnp.ndarray | None = None,
        bpar: jnp.ndarray | None = None,
        plan=None,
    ) -> jnp.ndarray:
        if apar is not None or bpar is not None:
            if chi_correction is not None:
                raise ValueError("pass either chi_correction or apar/bpar, not both")
            chi_correction = em_chi_correction(df.ndim, self.pre, apar, bpar)
        if bessel is None:
            bessel = self.pre.species.bessel

        def local(d, p, b, correction=None):
            return bracket(
                d,
                p,
                b,
                correction,
                self.pre,
                use_z2z=self.use_z2z,
                mixed_precision=self.mixed_precision,
                efun_sign=efun_sign,
                fft_prefactor=fft_prefactor,
                exclude_zero_mode=exclude_zero_mode,
            )

        if self.mesh is None:
            return local(df, phi, bessel, chi_correction)
        vel = ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")
        args = (df, phi, bessel)
        if chi_correction is not None:
            args += (chi_correction,)
        axes = (vel, (), vel, vel)[: len(args)]
        return sharding.velocity_map(local, self.mesh, args, axes, PartitionSpec(*vel))

    def _linear_rhs_terms(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        params: GKParams,
        grid: GridCoefficients,
        sp: SpeciesCoefficients,
        streaming: StreamingTables | None,
        *,
        apar_factor=None,
        bpar_factor=None,
        vpar_d=None,
        coll_term=None,
        apar=None,
        bpar=None,
    ) -> dict[str, jnp.ndarray]:
        """Return each linear-RHS term as a dict entry.

        Implements Terms I, II, IV, V, VII, VIII, X, XI + dissipation + collisions.
        The SBP orbit and damping couple species and are added after the per-species sum.

        chi = J0*phi - 2*vR*vpar*J0*apar + (2*mu*T/Z)*J1hat*bpar
        Drive terms V, VIII use chi/phi; Term VII uses gyro_phi only.

        Term I (streaming) and parallel dissipation share a fused 9-point stencil
        ('s_upar_tab'): exposed together in the dict as 'I_par_streaming_plus_diss'.
        """
        gyro_phi = sp.bessel * phi[None, None, :, :, :]

        gyro_chi = gyro_phi
        if apar is not None and apar_factor is not None:
            apar_b = apar[None, None, :, :, :]
            gyro_chi = gyro_chi + apar_factor * apar_b
        gyro_bpar_scaled = None
        if bpar is not None and bpar_factor is not None:
            gyro_bpar_scaled = bpar_factor * bpar[None, None, :, :, :]
            gyro_chi = gyro_chi + gyro_bpar_scaled

        kx = grid.kx_b.reshape(1, 1, 1, -1, 1)
        ky = grid.ky_b.reshape(1, 1, 1, 1, -1)
        kdotvd = sp.drift_x * kx + sp.drift_y * ky

        # term II: drift on perturbed distribution (β-independent)
        term_II_drift_df = -1j * kdotvd * df

        # term V: gradient drive on chi
        if streaming is None:
            assert sp.drive_per_ky is not None
            drive = sp.drive_per_ky * ky
        else:
            assert sp.dmaxwel_fm_ek is not None
            drive = sp.dmaxwel_fm_ek
        term_V_drive_chi = 1j * params.drive_scale * drive * gyro_chi

        # term VIII: curvature drift × F_M × phi (NOT chi -- verified vs GKW iphi_ga)
        # In the SBP energy the magnetic drift acts on h, even at zero gradient drive.
        curvature_scale = params.drive_scale if streaming is not None else 1.0
        curvature = (
            -1j * curvature_scale * sp.signz0 * kdotvd * (sp.fmaxwl / jnp.maximum(sp.tmp0, 1e-15))
        )
        term_VIII_curv_phi = curvature * gyro_phi

        # term X: parallel derivative of gyro-averaged bpar (B_par compression)
        # term XI: curvature drift × F_M × bpar coupling (B_par analog of VIII).
        # GKW vd_grad_phi_fm elem2 at linear_terms.f90:2664-2667; equivalent
        # to VIII with gyro_phi replaced by bpar_chi_factor*bpar.
        term_XI_curv_bpar = jnp.zeros_like(df)
        if gyro_bpar_scaled is not None:
            term_XI_curv_bpar = curvature * gyro_bpar_scaled

        term_hyper_diss = grid.hyper * df

        term_collisions = jnp.zeros_like(df) if coll_term is None else coll_term

        if streaming is None:
            return {
                "II_drift_df": term_II_drift_df,
                "V_drive_chi": term_V_drive_chi,
                "VIII_curv_phi": term_VIII_curv_phi,
                "XI_curv_bpar": term_XI_curv_bpar,
                "hyper_diss": term_hyper_diss,
                "collisions": term_collisions,
            }

        # Parallel streaming and Landau terms share the native stencil topology.
        assert self.pre.native is not None
        par_class = self.pre.native.par_stencil_class
        s_t7 = StencilTable(streaming.s_t7_tab, par_class)
        term_I_par, term_VII_landau = self._apply_parallel_dual(
            df, gyro_phi, StencilTable(streaming.s_upar_tab, par_class), s_t7
        )
        if vpar_d is None:
            out_d1, out_d4 = self._apply_vpar_dual(df, stencils.VPAR_D1, stencils.VPAR_D4)
        else:
            out_d1, out_d4 = vpar_d
        term_IV_trapping = sp.utrap * out_d1 / grid.dvp
        term_IV_vp_diss = params.disp_vp * sp.abs_dum2_vp * out_d4 / grid.dvp
        term_X_bpar_par = (
            jnp.zeros_like(df)
            if gyro_bpar_scaled is None
            else self._apply_parallel(gyro_bpar_scaled, s_t7)
        )

        # conservative parallel dissipation (CGYRO trick): subtract from the
        # dissipation its projection onto the F_M*J0*{1, vpar} components, so
        # disp_par sources neither Poisson nor Ampere (cures the EM low-ky
        # numerical instability, GKW issue #201).
        term_disp_proj = jnp.zeros_like(df)
        if streaming.projection is not None:
            projection = streaming.projection
            m0 = jnp.sum(projection.dproj_w0 * df, axis=(0, 1), keepdims=True)
            m1 = jnp.sum(projection.dproj_w1 * df, axis=(0, 1), keepdims=True)
            proj = projection.dproj_e0 * m0 + projection.dproj_e1 * m1
            term_disp_proj = -self._apply_parallel(
                proj, StencilTable(projection.s_disp_par_tab, par_class)
            )

        return {
            "I_par_streaming_plus_diss": term_I_par,
            "II_drift_df": term_II_drift_df,
            "IV_trapping": term_IV_trapping,
            "IV_vp_diss": term_IV_vp_diss,
            "V_drive_chi": term_V_drive_chi,
            "VII_landau_phi": term_VII_landau,
            "VIII_curv_phi": term_VIII_curv_phi,
            "X_bpar_par": term_X_bpar_par,
            "XI_curv_bpar": term_XI_curv_bpar,
            "hyper_diss": term_hyper_diss,
            "disp_par_conserve": term_disp_proj,
            "collisions": term_collisions,
        }

    def linear_stage(self, dg, geometry, params, pre, *, carry=None, plan=None):
        if pre.sbp is None:
            return super().linear_stage(dg, geometry, params, pre)
        moments, (phi, apar, bpar) = sbp_stage_fields(dg, params, pre, carry)
        df = g_to_f(dg, apar, params, pre)
        slope = self.linear_rhs(df, phi, geometry, params, pre, apar, bpar, moments=moments)
        return slope, phi, apar, bpar

    def linear_rhs(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: dict[str, jnp.ndarray],
        params: GKParams,
        pre: GKPre,
        apar: jnp.ndarray | None = None,
        bpar: jnp.ndarray | None = None,
        *,
        moments=None,
    ) -> jnp.ndarray:
        if df.ndim not in (5, 6):
            raise ValueError(f"linear_rhs: expected df with ndim 5 or 6, got {df.ndim}")
        vpar_d = None
        if self.mesh is not None and self.mesh.shape["vp"] > 1:
            vpar_d = self._vpar_dual_sharded(df)
        coll_term = None
        if collisions_on(params, pre):
            assert pre.collisions is not None
            coll_term = collision_term(df, params, pre.collisions, self.mesh)

        def per_species(f, sp, streaming, af, bf, derivatives, collisions):
            terms = self._linear_rhs_terms(
                f,
                phi,
                params,
                pre.grid,
                sp,
                streaming,
                apar_factor=af,
                bpar_factor=bf,
                vpar_d=derivatives,
                coll_term=collisions,
                apar=apar,
                bpar=bpar,
            )
            # Sum before vmap can reorder the term dictionary by key.
            return reduce(add, terms.values())

        apply = jax.vmap(per_species) if df.ndim == 6 else per_species
        total = apply(
            df,
            pre.species,
            pre.native.streaming if pre.native is not None else None,
            pre.fields.apar_chi_factor if apar is not None else None,
            pre.fields.bpar_chi_factor if bpar is not None else None,
            vpar_d,
            coll_term,
        )
        if pre.sbp is not None:
            if moments is None:
                moments = sbp_moments(df, pre)
            total += sbp_parallel_rhs(df, phi, bpar, params, pre, moments)
            origin = 0
            if pre.origin is not None:
                origin = origin_rate(df, params, pre.origin)[..., None, None]
            total = jnp.where(pre.sbp.active, total, origin)
        return total
