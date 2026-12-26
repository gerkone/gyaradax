"""Abstract base class for solver operations with backend dispatch.

Each backend (JAX, CUDA) provides a concrete implementation that is
constructed once from precomputed data and used throughout the solve.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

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


def em_chi_correction(pre, apar, bpar):
    """Electromagnetic correction using the same gyroaverage as the electrostatic term."""
    correction = None
    if apar is not None:
        correction = pre.fields.apar_chi_vfac * pre.species.bessel * apar
    if bpar is not None:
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

    def rk_stage(
        self, dg, fields, params, prev, acc, c_acc, c_stage, moments, *, plan, measure=None
    ):
        """Apply a fused update only for plans that explicitly request one."""
        raise NotImplementedError(f"{type(self).__name__} cannot execute {plan.rk}")

    @abstractmethod
    def nonlinear_term_iii(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
        *,
        apar: jnp.ndarray | None = None,
        bpar: jnp.ndarray | None = None,
        plan=None,
    ) -> jnp.ndarray:
        """Apply the ExB bracket with the prepared gyroaverage and optional magnetic fields."""
        raise NotImplementedError

    @abstractmethod
    def linear_rhs(
        self,
        df: jnp.ndarray,
        phi: jnp.ndarray,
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

    def linear_stage(self, dg, geometry, params, *, solved=None, plan=None):
        """Apply the field-coupled linear stage to the evolved distribution.

        ``solved`` holds the SBP moments and the fields of ``dg`` when they are already known.
        """
        phi, apar, bpar = solved[1] if solved else self.compute_fields(dg, geometry, params)
        df = g_to_f(dg, apar, params, self.pre) if apar is not None else dg
        slope = self.linear_rhs(df, phi, params, apar=apar, bpar=bpar)
        return slope, phi, apar, bpar
