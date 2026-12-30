"""Measure complete harmonic blocks of the staggered operator on periodic slabs."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from verification import wave_run
from verification.staggered.checks.adapter import Staggered
from verification.staggered.core.velocity import split, unfold


@dataclass
class Block:
    """Velocity columns in mass coordinates after removing the face phase."""

    fields: np.ndarray
    conservative: np.ndarray
    loss: np.ndarray
    leakage: float
    ns: int

    @property
    def total(self):
        return self.conservative + self.loss


def operator(slab, grid, closure, *, warp=0.0, spatial=0.0):
    """Use the wave driver convention of unit parallel frequency at the fundamental."""
    if slab.point.adiabatic and (len(slab.point.species) != 1 or slab.point.beta):
        raise ValueError("The adiabatic solver layout requires one kinetic ion and only phi")
    staggered = Staggered(closure, spatial)
    g, p = wave_run.inputs(staggered, slab.point, grid)
    if warp:
        if not abs(warp) < 1:
            raise ValueError("Transit map must be invertible")
        g["ffun"] = 1 / (2 * np.pi * (1 + warp * jnp.cos(2 * np.pi * g["sgrid"])))
        g["face_ffun"] = jnp.full(2, 1 / (2 * np.pi * (1 - warp)))
    p = replace(p, nlapar="apar" in slab.fields, nlbpar="bpar" in slab.fields)
    return staggered.solver(g, p)


def blocks(op, reference):
    """Inject every velocity basis vector and check the entire spatial output before projection."""
    n = op.shapes[0][-3]
    size = len(reference.mass)
    scale = jnp.asarray(reference.mass)
    eye = jnp.eye(size)
    shape = (*op.shapes[0][:-5], op.nv, op.shapes[0][-4], 1, 1, 1)

    def column(unit, theta):
        x = (unit / scale).reshape(shape)
        even, odd = split(x)
        centre = jnp.exp(1j * theta * jnp.arange(n))
        face = jnp.exp(1j * theta * (jnp.arange(n + 1) - 0.5))
        state = (even * centre[:, None, None], odd * face[:, None, None])
        parts, _ = op.parts(state)
        fields = op.fields(state)
        lost = [parts.pop(key) for key in op.losses if key in parts]
        free = op.project(tuple(sum(group) for group in zip(*parts.values(), strict=True)))
        loss = op.project(
            tuple(sum(group, jnp.zeros_like(x)) for x, *group in zip(state, *lost, strict=True))
        )

        def demodulate(pair):
            e, o = (unfold(x, s, op.nv).reshape(size, -1) for x, s in zip(pair, (1, -1)))
            full = e * centre.conj() + o[:, 1:] * face[1:].conj()
            return full * scale[:, None]

        samples = jnp.stack([demodulate(pair) for pair in (free, loss)])
        signals = jnp.stack(
            [
                u.ravel()[1:] * face[1:].conj() if i == 1 else u.ravel() * centre.conj()
                for i, u in enumerate(fields)
                if u is not None
            ]
        )

        def leak(a):
            return jnp.max(abs(a - a.mean(-1, keepdims=True))) / (1 + jnp.max(abs(a)))

        return signals.mean(-1), samples.mean(-1), jnp.maximum(leak(signals), leak(samples))

    batch = jax.jit(jax.vmap(column, in_axes=(0, None)))
    for j in range(n // 2 + 1):
        field, matrices, errors = map(np.asarray, batch(eye, 2 * np.pi * j / n))
        yield j, Block(field.T, *matrices.transpose(1, 2, 0), errors.max(), n)
