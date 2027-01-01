"""Staggered operator behind the interface of the shared verification cases."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.linalg import block_diag

from gyaradax.operators.precompute import stage_coefficients
from gyaradax.solver.filtered_probe import block_stability_limit
from verification import orbit_theory as ot
from verification.checkerboard_theory import Chain as DiagnosticChain
from verification.checkerboard_theory import charge_response
from verification.operators import Evolution, finish_trace

from ..core.chain import Chain, dense
from ..core.velocity import quadrature, split, unfold
from ..initialization import Sampling, initialize
from ..solver import Nodal
from .packets import PacketBudget
from .parallel.response import axis_factors


def unpack(x):
    """Expand packed right-face samples on a periodic turn."""
    e, o = split(x)
    return e, jnp.concatenate((o[..., -1:, :, :], o), axis=-3)


def pack(state, nv):
    e, o = state
    return unfold(e, 1, nv) + unfold(o[..., 1:, :, :], -1, nv)


class PeriodicDiagnostics(DiagnosticChain):
    """Use the actual closed gradient and quadrature for the checkerboard diagnostics."""

    def __post_init__(self):
        super().__post_init__()
        grid = Chain(self.ns, self.blocks, True)
        self.norm = grid.wc / self.ns
        self.q = dense(grid.q, grid.n)


@dataclass(frozen=True)
class Staggered:
    """Even velocity parity at the centres and odd parity at the faces of each cell."""

    closure: float = 0.0
    spatial: float = 0.0

    # the production damping stays off
    strength = 0.0
    nyquist_rates = None
    # the parities live on different points, so only the energy bound is exact
    claims = frozenset({"no energy growth"})

    @property
    def undamped(self):
        return Staggered()

    @property
    def parameters(self):
        return {
            "parallel_closure": "sbp_4_2_linked",
            "sbp_damping": "curvature",
            "sbp_origin": "frozen",
            "sbp_disp": 0.0,
            "disp_par": None,
        }

    def labels(self, ns, nmu):
        labels = {
            "parallel_closure": "staggered",
            "sbp_damping": None,
            "disp_par": 0.0,
            "closure": self.closure,
            "spatial": self.spatial,
        }
        factors = self.mu_factors(nmu)
        return labels if factors is None else {**labels, "mu_factors": factors.tolist()}

    def mu_factors(self, nmu):
        return None if nmu == 1 else axis_factors(nmu)

    def geometry(self, g):
        return quadrature(g)

    def first_sample(self, meta, centres):
        """Interpolate the odd part of an analytic packet from the faces to the centres."""
        n = meta["ns"] * meta["blocks"]
        f = ot.packet(np.arange(n + 1) / meta["ns"] - 0.5)
        sampled = np.empty(n, complex)
        sampled[1:-1] = (-f[:-3] + 9 * (f[1:-2] + f[2:-1]) - f[3:]) / 16
        edge = np.array([5, 15, -5, 1]) / 16
        sampled[0], sampled[-1] = edge @ f[:4], edge @ f[:-5:-1]
        if meta["case"] != "P4":
            return (centres + sampled) / 2
        g = ot.mode(meta)[1]
        even = (g + g[:, ::-1]) / 2
        odd = (g - g[:, ::-1]) / 2
        return even.reshape(-1, 1) * centres + odd.reshape(-1, 1) * sampled

    def solver(self, g, p):
        return Nodal(g, p, closure=self.closure, spatial=self.spatial, constrain_origin=False)

    def coefficients(self, g, p, *, limit):
        """Production coefficients for the observation, with the RK4 limit of the staggered rate."""
        pre = stage_coefficients(g, p)
        if not limit:
            return pre
        op = self.solver(g, replace(p, non_linear=False))
        start, unravel = ravel_pytree(tuple(jnp.zeros(x, complex) for x in op.shapes))

        def rate(x):
            return ravel_pytree(op.rhs(unravel(x)))[0]

        cap = float(block_stability_limit(rate, start.shape, jax.random.key(0)))
        if not 0 < cap < np.inf:
            raise ValueError(f"RK4 stability estimate failed (limit={cap})")
        return replace(pre, linear_dt_limit=cap)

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
        """Advance both grids, launching the faces from ``sample`` where a case supplies it."""
        op = self.solver(g, p)
        dt = duration / (substeps * samples)
        maps = [Sampling(c) for c in op.chains]
        faces = None if sample is None else jnp.asarray(sample(np.arange(op.n + 1)))
        state = initialize(op, initial, faces=faces)
        budget = None if budget_direction is None else PacketBudget(op, budget_direction)

        def centres(u):
            pieces = []
            for m in maps:
                observed = m.observe(m.chain.gather(u[1], 1))
                if not m.chain.grid.closed:
                    observed = jnp.pad(observed, ((0, 0), (0, 0), (1, 1)))
                pieces.append(observed)
            cells = (..., op.cells, slice(None), slice(None))
            return unfold(u[0][cells], 1, op.nv) + unfold(op.scatter(pieces, 0)[cells], -1, op.nv)

        def advance(u, _):
            if budget is None:
                v, history = op.advance(u, dt, substeps), None
            else:
                v, history = budget.advance(u, dt, substeps)
            return v, (observe(centres(u)), history)

        @jax.jit
        def run(u):
            final, (trace, history) = jax.lax.scan(advance, u, None, length=samples)
            last = None
            if history is not None:
                last = budget.measure(final, op.stage(final))
            return centres(final), trace, history, last

        final, trace, history, last = run(state)
        if history is not None:
            history = finish_trace(history.reshape(samples * substeps, -1), last)
        if not np.isfinite(final).all():
            raise FloatingPointError("Nonfinite staggered state")
        return Evolution(final, finish_trace(trace, observe(final)), dt, history)

    def stepper(self, g, p, dt, substeps):
        op = self.solver(g, p)

        def potential(u):
            return op.fields(unpack(u))[0][:, 0, 0]

        def step(u):
            return pack(op.advance(unpack(u), dt, substeps), op.nv)

        return potential, step

    def probe(self, g, p, states):
        op = self.solver(g, p)

        def stage(u):
            state = unpack(u[..., None, None])
            phi = op.fields(state)[0]
            free = pack(op.rhs(state, dissipative=False), op.nv)
            total = pack(op.rhs(state), op.nv)
            return phi[:, 0, 0], free[..., 0, 0], total[..., 0, 0]

        return tuple(map(np.asarray, jax.jit(jax.vmap(stage))(jnp.asarray(states, dtype=complex))))

    def bracket(self, g, p):
        op = self.undamped.solver(g, p)

        def evaluate(u):
            state = unpack(u)
            rate = op.project(op.bracket(state, op.lift(state)[1]))
            return pack(rate, op.nv), op.fields(rate)[0]

        return jax.jit(evaluate)

    # independent references of this discretization

    def chain(self, ns, blocks=1, closed=True):
        if not closed:
            raise ValueError("Open lines use the packet budget instead of a reduced chain")
        return PeriodicDiagnostics(ns, blocks)

    def modes(self, ns):
        """Harmonics are exact eigenvectors, so none is taken from the derivative matrix."""
        for label, k in (("constant", 0), ("resolved", 1), ("edge", ns // 2)):
            theta = 2 * np.pi * k / ns
            yield label, k, ns * theta, np.exp(1j * theta * np.arange(ns))

    def lift(self, velocity, profile):
        phase = np.exp(0.5j * np.angle(profile[1] / profile[0]))
        mirror = velocity[:, ::-1]
        return (velocity + mirror + phase * (velocity - mirror)) / 2

    def electrostatic(self, chain, k, me, scale):
        """Assemble CB6 and CB9. Two velocities have no velocity damping window."""
        if self.spatial:
            raise ValueError("CB6 and CB9 have no reference for the spatial damping")
        _, _, _, b, polar = charge_response(k, me, 2, 1, 2.0)
        b = b.reshape(chain.size, 4)
        h = np.eye(4) + b[:, :, None] * b[:, None, :] / polar[:, None, None]
        v = np.diag([-1, 1, -1 / np.sqrt(me), 1 / np.sqrt(me)])
        even = np.kron(np.eye(2), np.ones((2, 2)) / 2)
        op = np.kron(chain.q, v @ even) - np.kron(chain.q.T, v @ (np.eye(4) - even))
        stage = -scale * chain.ns * op @ block_diag(*h)
        return b, polar, block_diag(*(b / polar[:, None])), stage, np.zeros_like(stage)
