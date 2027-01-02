"""Account for the energy of an open packet."""

import jax
import jax.numpy as jnp
import numpy as np


def _edges(x):
    return jnp.concatenate((x[..., :4], x[..., -4:]), axis=-1)


def _basis(n):
    rows = np.zeros((8, n))
    rows[np.arange(8), np.r_[:4, -4:0]] = 1
    return jnp.asarray(rows)


class _Cut:
    """Crossing blocks of the weak gradient, independent of the implemented divergence."""

    def __init__(self, grid, direction):
        centres, faces = _basis(len(grid.x)), _basis(len(grid.y))
        transpose = jax.linear_transpose(grid.q, centres)
        self.rows = jax.jit(transpose)(faces)[0][:, 4:-4]
        self.columns = jax.jit(grid.q)(centres)[:, 4:-4]
        self.upstream = tuple(
            ((grid.n - nodes if direction > 0 else nodes) >= grid.ns / 2).astype(float)
            for nodes in (grid.x, grid.y)
        )

    def inward(self, even, current):
        """Contract the two off-diagonal blocks of Q with the lifted packet."""
        at_faces = even[..., 4:-4] @ self.rows.T
        at_centres = current[..., 4:-4] @ self.columns.T
        power = _edges(current).conj() * at_faces - _edges(even).conj() * at_centres
        return power.real.sum(axis=(0, -1))


class PacketBudget:
    """Advance a slab packet and record the budget from the first stage of each step."""

    def __init__(self, op, direction):
        self.op = op
        self.cuts = {i: _Cut(op.chains[i].grid, direction) for i in op.ends.indices}

    def advance(self, state, dt, count):
        """Return the final state and the budget before each RK4 step."""

        def step(u, _):
            first = self.op.stage(u)
            return self.op.step(u, dt, first=first), self.measure(u, first)

        return jax.lax.scan(step, self.op.project(state), None, length=count)

    def measure(self, state, stage):
        """Sum the energy budget over open lines of a slab packet."""
        losses = [stage.rates[k] for k in self.op.losses if k in stage.rates]
        return sum(
            _budget(self.op.chains[i], cut, state, stage.z, stage.weak[i], stage.outward[i], losses)
            for i, cut in self.cuts.items()
        )


def _budget(chain, cut, state, lifted, weak, outward, losses):
    """Measure undriven energy, end loss and flux through interior cuts."""
    x = [chain.gather(v, i) for i, v in enumerate(state)]
    z = [chain.gather(v, i) for i, v in enumerate(lifted)]
    energy = core = work = upstream = 0.0
    inward = cut.inward(z[0], chain.current * z[1])
    for v, h, mass, rate, mask in zip(x, z, chain.weak_mass, weak, cut.upstream, strict=True):
        density = (v.conj() * h * mass).real.sum(axis=0) / 2
        energy += density.sum(axis=-1)
        core += density[..., 4:-4].sum(axis=-1)
        upstream += density @ mask
        work += (h.conj() * rate).real.sum(axis=(0, -1))
    loss = jnp.zeros_like(energy)
    core_loss = jnp.zeros_like(core)
    for pair in losses:
        for i, rate in enumerate(pair):
            weak_rate = chain.gather(rate, i) * chain.weak_mass[i]
            power = (z[i].conj() * weak_rate).real.sum(axis=0)
            loss -= power.sum(axis=-1)
            core_loss -= power[..., 4:-4].sum(axis=-1)
    return jnp.stack(
        (energy, core, outward, inward, work + outward, loss, core_loss, upstream), axis=-1
    ).sum(axis=0)
