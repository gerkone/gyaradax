"""Centre-sampled input, observation and discrete energy accounting for registered cases."""

from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson

from .chain import interpolate
from .grid import split, unfold
from .operator import Reference


class Sampling:
    """Convert distribution samples on an unfolded chain at the verification interface."""

    def __init__(self, chain):
        self.chain = chain
        a = chain.grid
        if not a.closed:
            self.back = interpolate(a.y, a.x)

    @cached_property
    def inverse(self):
        # minimize second differences in the one direction left free by centre sampling
        second = np.diff(np.eye(self.back.shape[1]), n=2, axis=0)
        null = np.linalg.svd(self.back, full_matrices=True)[2][-1]
        inverse = np.linalg.pinv(self.back)
        v = second @ null
        return inverse - np.outer(null, v @ (second @ inverse) / (v @ v))

    def lift(self, x):
        a = self.chain.grid
        return a.shift(x) if a.closed else x @ self.inverse.T

    def observe(self, x):
        a = self.chain.grid
        return a.shift_t(x) if a.closed else x @ self.back.T


def budgets(op, lines, state):
    """Return the packet budget of each requested (chain, line) pair."""
    h, _ = op.lift(state)
    z = tuple(x / t.fm for x, t in zip(h, op.grids, strict=True))
    weak, outward = op.stream(z)
    rows = []
    for chain, i in lines:
        k = op.chains.index(chain)
        rows.append(_budget(chain, state, z, weak[k], outward[k])[i])
    return jnp.stack(rows)


def _budget(chain, state, lifted, weak, outward):
    """Measure undriven energy, end loss and flux through interior cuts on every line."""
    x = [chain.gather(v, i) for i, v in enumerate(state)]
    z = [chain.gather(v, i) for i, v in enumerate(lifted)]
    energy = core = work = 0.0
    masks = []
    for v, h, scale, norm, rate in zip(x, z, chain.scale, chain.norm, weak, strict=True):
        density = (v.conj() * h * scale * norm).real.sum(axis=0) / 2
        mask = np.zeros(v.shape[-1])
        mask[4:-4] = 1.0
        masks.append(mask)
        energy += density.sum(axis=-1)
        core += density @ mask
        work += (h.conj() * rate).real.sum(axis=(0, 2))
    q = chain.grid.q
    cut = q(masks[0] * z[0]) - masks[1] * q(z[0])
    inward = ((chain.current * z[1]).conj() * cut).real.sum(axis=(0, 2))
    return jnp.stack((energy, core, outward, inward, work + outward), axis=-1)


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


def integrate(
    initial,
    g,
    p,
    pre,
    duration,
    samples,
    safety,
    observe,
    substeps,
    *,
    closure,
    audit=None,
):
    """Advance the same two-grid state for open packets, periodic orbits and waves."""
    op = Reference(g, p, closure=closure, constrain_origin=False)
    dt = duration / (substeps * samples)
    maps = [Sampling(c) for c in op.chains]
    e, o = split(initial)
    state = op.project(
        op.assemble([(m.chain.gather(e, 0), m.lift(m.chain.gather(o, 0))) for m in maps])
    )

    def centres(u):
        pieces = [m.observe(m.chain.gather(u[1], 1)) for m in maps]
        return unfold(u[0], 1, op.nv) + unfold(op.scatter(pieces, 0), -1, op.nv)

    measure = None
    if audit is not None:
        excited = [
            (c, i)
            for c in op.chains
            if not c.grid.closed
            for i, (path, iy) in enumerate(zip(c.paths, c.iys, strict=True))
            if np.any(initial[..., path, iy])
        ]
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
            for (c, _), log in zip(excited, history.swapaxes(0, 1), strict=True)
        )
    final = centres(final)
    trace = np.concatenate((np.asarray(trace), np.asarray(observe(final))[None]))
    if not np.isfinite(trace).all() or not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite staggered trace")
    return final, trace, dt
