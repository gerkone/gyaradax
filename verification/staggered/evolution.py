"""Centre-sampled input, observation and discrete energy accounting for registered cases."""

from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson

from .chain import interpolate
from .grid import split
from .operator import Reference


class Sampling:
    """Convert distribution samples on an unfolded chain at the verification interface."""

    def __init__(self, chain):
        self.chain = chain
        a = chain.grid
        self.back = a.shift.T if a.closed else interpolate(a.y, a.x)

    @cached_property
    def lift(self):
        if self.chain.grid.closed:
            return self.back.T
        # minimize second differences in the one direction left free by centre sampling
        second = np.diff(np.eye(self.back.shape[1]), n=2, axis=0)
        null = np.linalg.svd(self.back, full_matrices=True)[2][-1]
        inverse = np.linalg.pinv(self.back)
        v = second @ null
        return inverse - np.outer(null, v @ (second @ inverse) / (v @ v))


def budgets(op, chains, state):
    h, _ = op.lift(state)
    z = tuple(x / t.fm for x, t in zip(h, op.grids, strict=True))
    return jnp.stack([_budget(c, state, z) for c in chains])


def _budget(chain, state, lifted):
    """Measure undriven packet energy, end loss and flux through interior cuts."""
    x = [chain.gather(v, i) for i, v in enumerate(state)]
    z = [chain.gather(v, i) for i, v in enumerate(lifted)]
    weak, outward = chain.stream(*z)
    energy = core = work = 0.0
    masks = []
    for v, h, scale, norm, rate in zip(x, z, chain.scale, chain.norm, weak, strict=True):
        density = (v.conj() * h * scale * norm).real.sum(axis=1) / 2
        mask = np.zeros(len(v))
        mask[4:-4] = 1.0
        masks.append(mask)
        energy += density.sum()
        core += mask @ density
        work += jnp.vdot(h, rate).real
    cut = chain.grid.q * (masks[0][None, :] - masks[1][:, None])
    inward = jnp.vdot(chain.current * z[1], cut @ z[0]).real
    return jnp.stack((energy, core, outward, inward, work + outward))


def summary(chain, history, dt, duration):
    total, core, outward, inward, defect = history.T
    outflow = simpson(outward, dx=dt) / total[0]
    return {
        "centres": len(chain.grid.x),
        "faces": len(chain.grid.y),
        "initial_energy": total[0],
        "residual_energy_fraction": total[-1] / total[0],
        "net_outflow_fraction": outflow,
        "energy_balance_defect": 1 - total[-1] / total[0] - outflow,
        "interior_balance_defect": (core[-1] - core[0] - simpson(inward, dx=dt)) / total[0],
        "max_work_defect": np.max(abs(defect)) * duration / total[0],
    }


def integrate(initial, g, p, pre, duration, samples, safety, observe, substeps, *, audit=None):
    """Advance the same two-grid state for open packets, periodic orbits and waves."""
    op = Reference(g, p, strength=0.0, constrain_origin=False)
    dt = duration / (substeps * samples)
    maps = [Sampling(c) for c in op.chains]
    e, o = split(initial)
    state = op.project(
        op.assemble([(m.chain.gather(e, 0), m.lift @ m.chain.gather(o, 0)) for m in maps])
    )

    def centres(u):
        pieces = [m.back @ m.chain.gather(u[1], 1) for m in maps]
        return u[0] + op.scatter(pieces, 0)

    measure = None
    if audit is not None:
        excited = [c for c in op.chains if not c.grid.closed and np.any(initial[..., c.path, c.iy])]
        if not excited or p.non_linear or p.collisions:
            raise ValueError("The packet budget requires excited collisionless linear open chains")

        def measure(u):
            return budgets(op, excited, u)

    def sample(u, _):
        nxt, work = op.advance(u, dt, substeps, measure=measure)
        return nxt, (observe(centres(u)), work)

    final, (trace, work) = jax.lax.scan(sample, state, None, length=samples)
    if measure is not None:
        history = np.concatenate(
            (np.asarray(work).reshape(-1, len(excited), 5), np.asarray(measure(final))[None])
        )
        audit.extend(
            summary(c, log, dt, duration)
            for c, log in zip(excited, history.swapaxes(0, 1), strict=True)
        )
    final = centres(final)
    trace = np.concatenate((np.asarray(trace), np.asarray(observe(final))[None]))
    if not np.isfinite(trace).all() or not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite staggered trace")
    return final, trace, dt
