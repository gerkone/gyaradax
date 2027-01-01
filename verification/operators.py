"""Interface between the verification cases and the parallel operator under test.

A case prescribes the geometry, the initial state, the observable and the reference.
An operator supplies the discretization. No case refers to a particular operator, and
no reference value comes from one. States cross the interface as signed distributions at
the cell centres, shaped (species, vpar, mu, s, kx, ky).
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from verification.checkerboard_theory import (
    VOLUME_FORMS,
    Chain,
    electrostatic_stage,
    kinetic_modes,
)
from verification.sbp_slab import evolve


class Evolution(NamedTuple):
    """Sampled distribution observables with an optional energy budget at every RK4 step."""

    final: jax.Array
    trace: np.ndarray
    dt: float
    budget: np.ndarray | None


def finish_trace(trace, final):
    """Append the last observation to a sampled trace."""
    result = np.concatenate((np.asarray(trace), np.asarray(final)[None]))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite RK4 trace, reduce the timestep")
    return result


@dataclass(frozen=True)
class Collocated:
    """Production closures, with the whole distribution and all fields at the cell centres."""

    closure: str = "sbp_4_2_linked"
    damping: str = "curvature"
    strength: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("Expected a finite nonnegative strength")
        if self.closure == "native" and self.damping != "curvature":
            raise ValueError("The native closure has no damping variants")

    @property
    def undamped(self):
        return replace(self, strength=0.0)

    @property
    def parameters(self):
        """Fields of GKParams that select this operator."""
        return {
            "parallel_closure": self.closure,
            "sbp_damping": self.damping,
            "sbp_origin": "frozen",
            "sbp_disp": None if self.closure == "native" else self.strength,
            "disp_par": self.strength if self.closure == "native" else None,
        }

    @property
    def claims(self):
        """Named exact properties of this operator, tested by the cases that refer to them."""
        native = self.closure == "native"
        claims = set()
        # curvature damping acts on f and couples the waves, the native ends do not separate them
        if not native and not (self.damping == "curvature" and self.strength):
            claims.add("decoupled waves")
        # the native damping of f can add energy when the species speeds differ
        if not native or not self.strength:
            claims.add("no energy growth")
        return frozenset(claims)

    def labels(self, ns, nmu):
        """Entries identifying the operator in a trace.

        An operator whose quadrature differs from the production rules adds ``mu_factors``,
        its perpendicular weights relative to the midpoint rule.
        """
        return {
            "parallel_closure": self.closure,
            "sbp_damping": self.damping,
            "disp_par": self.strength,
        }

    def mu_factors(self, nmu):
        """Perpendicular weights relative to the midpoint rule, None if they are equal."""

    def geometry(self, g):
        """Replace the velocity quadrature of a case geometry where the operator needs it."""
        return g

    def first_sample(self, meta, centres):
        """Predict the first observation of a packet, None if it is the sampled launch."""

    def coefficients(self, g, p, *, limit):
        """Production coefficients, with the largest stable RK4 step of this operator if requested."""
        return (linear_precompute if limit else stage_coefficients)(g, p)

    def evolve(
        self,
        initial,
        g,
        p,
        pre,
        duration,
        samples,
        observe,
        substeps,
        *,
        sample=None,
        budget_direction=None,
    ):
        """Advance by RK4 and observe the state at every interval including both ends.

        Args:
            initial: Launch at the cell centres.
            g: Geometry returned by ``geometry``.
            p: Run parameters including ``parameters``.
            pre: Result of ``coefficients``, also used by the observation.
            duration: Time span of the trace.
            samples: Number of observation intervals.
            observe: Function of a state at the cell centres.
            substeps: RK4 steps per interval.
            sample: Launch as a function of the positions in one block, in cells from its
                lower end. Given where the case has a closed form.
            budget_direction: Propagation sign for a packet with a separate discrete budget.

        Returns:
            Final state at the cell centres, observations, timestep and optional step budget.
            Collocated packet balances use the observed centre samples directly.
        """
        dt = duration / (samples * substeps)

        def step(u, _):
            return evolve(u, g, p, pre, dt, substeps), observe(u)

        final, trace = jax.lax.scan(step, initial, None, length=samples)
        return Evolution(final, finish_trace(trace, observe(final)), dt, None)

    def stepper(self, g, p, dt, substeps):
        """Return the potential and the RK4 advance of a single-mode electrostatic state."""
        pre = stage_coefficients(g, p)
        ops = create_ops(pre, p)

        def potential(u):
            return ops.compute_fields(u, g, p)[0][:, 0, 0]

        def step(u):
            return evolve(u, g, p, pre, dt, substeps)

        return potential, step

    def probe(self, g, p, states):
        """Measure the potential, the undamped and the total rate of electrostatic states."""

        def bind(params):
            return create_ops(stage_coefficients(g, params), params)

        ops = bind(p)
        undamped = replace(p, **self.undamped.parameters)
        free = bind(undamped) if self.strength else ops

        def stage(state):
            f = state[..., None, None]
            phi = ops.compute_fields(f, g, p)[0]
            central = free.linear_rhs(f, phi, undamped)
            total = ops.linear_rhs(f, phi, p)
            return phi[:, 0, 0], central[..., 0, 0], total[..., 0, 0]

        values = jax.device_get(jax.jit(jax.vmap(stage))(jnp.asarray(states, dtype=complex)))
        if not all(np.isfinite(v).all() for v in values):
            raise FloatingPointError("Nonfinite kinetic probe")
        return values

    def bracket(self, g, p):
        """Return the nonlinear rate of a state and the potential of that rate."""
        ops = create_ops(stage_coefficients(g, p), p)

        def evaluate(u):
            rate = ops.nonlinear_term_iii(u, ops.compute_fields(u, g, p)[0])
            return rate, ops.compute_fields(rate, g, p)[0]

        return evaluate

    # independent references of this discretization

    @property
    def form(self):
        """Weak form of the volume damping."""
        return VOLUME_FORMS["native" if self.closure == "native" else self.damping]

    @property
    def nyquist_rates(self):
        """Closed-form decay rates of the even-grid carrier per species, None if coupled."""
        return self.form.nyquist_rates

    def chain(self, ns, blocks=1, closed=True):
        """Norm and derivative on the cells of a field line."""
        return Chain(ns, blocks, closed, self.closure)

    def modes(self, ns):
        """Yield label, target harmonic, derivative eigenvalue and profile."""
        return kinetic_modes(self.chain(ns))

    def lift(self, velocity, profile):
        """Shift a velocity eigenfunction onto the points where the operator stores it."""
        return velocity

    def electrostatic(self, chain, k, me, scale):
        """Charge row, polarization, field matrix, central rate and loss of CB6 and CB9."""
        return electrostatic_stage(chain, self.form, k, me, scale, self.strength)
