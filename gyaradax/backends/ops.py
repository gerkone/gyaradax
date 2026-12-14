"""Abstract base class for solver operations with backend dispatch.

Each backend (JAX, CUDA) provides a concrete implementation that is
constructed once from precomputed data and used throughout the solve.
"""

from abc import ABC, abstractmethod
from typing import Dict

import jax.numpy as jnp

from gyaradax.core.state import GKPre
from gyaradax.backends.planning import ExecutionPlan
from gyaradax.operators.fields import _compute_fields, g_to_f

_warned = set()


def warn_once(logger, msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.warning(msg)


def em_chi_correction(ndim: int, pre, apar=None, bpar=None):
    """Velocity-dependent electromagnetic part of ``chi = J0 phi + correction``.

    Args:
        ndim: Dimension of the distribution (5 or 6).
        pre: Precomputed coefficients with ``apar_chi_factor`` / ``bpar_chi_factor``.
        apar: A_par, (ns, nkx, nky), or None.
        bpar: B_par, (ns, nkx, nky), or None.

    Returns:
        The correction broadcast to the distribution's shape, or None without EM fields.
    """
    chi_corr = None
    if apar is not None and pre.fields.apar_chi_factor is not None:
        apar_b = apar[jnp.newaxis, jnp.newaxis, :, :, :]
        if ndim == 6:
            apar_b = apar_b[jnp.newaxis]
        chi_corr = pre.fields.apar_chi_factor * apar_b
    if bpar is not None and pre.fields.bpar_chi_factor is not None:
        bpar_b = bpar[jnp.newaxis, jnp.newaxis, :, :, :]
        if ndim == 6:
            bpar_b = bpar_b[jnp.newaxis]
        bpar_chi = pre.fields.bpar_chi_factor * bpar_b
        chi_corr = bpar_chi if chi_corr is None else chi_corr + bpar_chi
    return chi_corr


class SolverOps(ABC):
    """Field solve, linear RHS and nonlinear bracket of one backend.

    Built once from the precomputed coefficients by :func:`gyaradax.backends.create_ops`
    and registered as a pytree, so it can be closed over or passed into ``jit``.
    """

    def __init__(
        self,
        pre: GKPre,
        use_z2z: bool = False,
        mixed_precision: bool = True,
        mesh=None,
    ):
        self.pre = pre
        self.use_z2z = use_z2z
        self.mixed_precision = mixed_precision
        # device mesh of a sharded run (None on a single device)
        self.mesh = mesh

    def tree_flatten(self) -> tuple[tuple[GKPre], tuple]:
        return (self.pre,), (self.use_z2z, self.mixed_precision, self.mesh)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (pre,) = children
        use_z2z, mixed_precision, mesh = aux_data
        return cls(pre, use_z2z=use_z2z, mixed_precision=mixed_precision, mesh=mesh)

    @abstractmethod
    def plan(self, dg, params, pre: GKPre) -> ExecutionPlan:
        """Resolve static stage decisions for the supplied distribution layout."""

    def rk_stage(self, dg, fields, params, pre, prev, acc, c_acc, c_stage, moments, *, plan):
        """Apply a fused update only for plans that explicitly request one."""
        raise NotImplementedError(f"{type(self).__name__} cannot execute {plan.rk}")

    @abstractmethod
    def nonlinear_term_iii(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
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
        """Compute term III (nonlinear ExB advection) via pseudospectral method.

        Backend must handle both 5D (nv, nmu, ns, nkx, nky) and 6D (nsp, nv, nmu, ns, nkx, nky) df,
        or raise NotImplementedError/ValueError if unsupported.

        Mixed precision is controlled by self.mixed_precision (set at construction time).

        Args:
            df: Distribution function, 5D or 6D
            phi: Electrostatic potential (ns, nkx, nky)
            geometry: Geometry dict with grid and metric data
            efun_sign: Sign factor for ExB bracket
            fft_prefactor: Prefactor for FFT
            exclude_zero_mode: Zero out (kx=0, ky=0) mode
            bessel: Optional Bessel function array
            chi_correction: Optional velocity-dependent EM correction added to J0*phi
            apar: A_par (ns, nkx, nky), or None. The advecting potential becomes
                chi = J0*phi + apar_chi_factor*apar + bpar_chi_factor*bpar.
            bpar: B_par (ns, nkx, nky), or None.

        Returns:
            Nonlinear RHS contribution (same shape as df)

        Raises:
            ValueError: If df has an unsupported shape, or if ``chi_correction`` is
                given together with ``apar`` / ``bpar``.
        """
        raise NotImplementedError

    @abstractmethod
    def linear_rhs(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        params,
        pre,
        apar: jnp.ndarray | None = None,
        bpar: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Compute linear RHS for 5D (single species) or 6D (multi-species) df.

        Implements Terms I, II, IV, V, VII, VIII, X, XI + dissipation.
        With apar or bpar it includes the electromagnetic coupling terms.
        Backend must handle both 5D and 6D cases, or raise NotImplementedError/ValueError.

        Args:
            df: Distribution function, 5D (nv, nmu, ns, nkx, nky) or 6D (nsp, nv, nmu, ns, nkx, nky)
            phi: Electrostatic potential (ns, nkx, nky)
            geometry: Geometry dict with grid and metric data
            params: GKParams with physical parameters
            pre: GKPre with precomputed coefficients
            apar: Parallel vector potential (ns, nkx, nky), None for electrostatic
            bpar: Parallel magnetic perturbation (ns, nkx, nky), or None

        Returns:
            RHS contribution (same shape as df)

        Raises:
            ValueError: If df has an unsupported shape.
        """
        raise NotImplementedError

    def compute_fields(self, dg: jnp.ndarray, geometry, params, pre, *, strategy=None):
        return _compute_fields(dg, geometry, params, pre)

    def linear_stage(self, dg, geometry, params, pre, *, carry=None, plan=None):
        """Apply the field-coupled linear stage to the evolved distribution."""
        phi, apar, bpar = self.compute_fields(dg, geometry, params, pre)
        slope = self.linear_rhs_from_g(dg, phi, geometry, params, pre, apar=apar, bpar=bpar)
        return slope, phi, apar, bpar

    def linear_rhs_from_g(
        self,
        dg: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        params,
        pre,
        apar: jnp.ndarray | None = None,
        bpar: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Linear RHS from the mixed variable g: :meth:`linear_rhs` of ``f = g_to_f(g)``.

        Backends may form f inside the kernel instead.

        Args:
            dg: Mixed variable g, 5D or 6D.
            phi: Potential, (ns, nkx, nky).
            geometry: Geometry dict.
            params: Run parameters.
            pre: Precomputed coefficients.
            apar: A_par, (ns, nkx, nky), or None.
            bpar: B_par, (ns, nkx, nky), or None.

        Returns:
            The linear RHS, same shape as ``dg``.
        """
        # backends may fuse the g -> f conversion
        df = g_to_f(dg, apar, params, pre) if apar is not None else dg
        return self.linear_rhs(df, phi, geometry, params, pre, apar=apar, bpar=bpar)
