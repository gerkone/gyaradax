"""Abstract base class for solver operations with backend dispatch.

Each backend (JAX, CUDA) provides a concrete implementation that is
constructed once from precomputed data and used throughout the solve.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict

import jax.numpy as jnp
from jax.sharding import Mesh

from gyaradax.core.state import GKPre
from gyaradax.backends.planning import ExecutionPlan
from gyaradax.operators.fields import _compute_fields, g_to_f

_warned = set()


def warn_once(logger, msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        logger.warning(msg)


def em_chi_correction(pre, bessel, apar=None, bpar=None):
    """Electromagnetic correction using the same gyroaverage as the electrostatic term."""
    correction = None
    if apar is not None and pre.fields.apar_chi_vfac is not None:
        correction = pre.fields.apar_chi_vfac * bessel * apar
    if bpar is not None and pre.fields.bpar_chi_factor is not None:
        compression = pre.fields.bpar_chi_factor * bpar
        correction = compression if correction is None else correction + compression
    return correction


@dataclass(eq=False)
class SolverOps(ABC):
    """Field solve, linear RHS and nonlinear bracket of one backend.

    Built once from the precomputed coefficients by :func:`gyaradax.backends.create_ops`
    and registered as a pytree, so it can be closed over or passed into ``jit``.
    """

    pre: GKPre
    mixed_precision: bool = field(kw_only=True, default=True, metadata={"static": True})
    mesh: Mesh | None = field(kw_only=True, default=None, metadata={"static": True})

    @abstractmethod
    def plan(self, dg, params) -> ExecutionPlan:
        """Resolve static stage decisions for the supplied distribution layout."""

    def rk_stage(self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan):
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
                chi = J0*phi + apar_chi_vfac*J0*apar + bpar_chi_factor*bpar.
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
            apar: Parallel vector potential (ns, nkx, nky), None for electrostatic
            bpar: Parallel magnetic perturbation (ns, nkx, nky), or None

        Returns:
            RHS contribution (same shape as df)

        Raises:
            ValueError: If df has an unsupported shape.
        """
        raise NotImplementedError

    def compute_fields(self, dg: jnp.ndarray, geometry, params, *, strategy=None):
        pre = self.pre
        return _compute_fields(dg, geometry, params, pre)

    def linear_stage(self, dg, geometry, params, *, carry=None, plan=None):
        """Apply the field-coupled linear stage to the evolved distribution."""
        phi, apar, bpar = self.compute_fields(dg, geometry, params)
        slope = self.linear_rhs_from_g(dg, phi, geometry, params, apar=apar, bpar=bpar)
        return slope, phi, apar, bpar

    def linear_rhs_from_g(
        self,
        dg: jnp.ndarray,
        phi: jnp.ndarray,
        geometry: Dict[str, jnp.ndarray],
        params,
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
            apar: A_par, (ns, nkx, nky), or None.
            bpar: B_par, (ns, nkx, nky), or None.

        Returns:
            The linear RHS, same shape as ``dg``.
        """
        # backends may fuse the g -> f conversion
        pre = self.pre
        df = g_to_f(dg, apar, params, pre) if apar is not None else dg
        return self.linear_rhs(df, phi, geometry, params, apar=apar, bpar=bpar)
