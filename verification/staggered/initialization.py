"""Nodal distribution import and point sampling on connected chains."""

from functools import cached_property, partial

import jax.numpy as jnp
import numpy as np

from .core.chain import spectral
from .core.interpolation import Band, interpolate
from .core.velocity import split


class Sampling:
    """Convert distribution samples on an unfolded chain at the verification interface."""

    def __init__(self, chain):
        self.chain = chain

    @cached_property
    def lift(self):
        a = self.chain.grid
        return partial(spectral, a.sample_phase) if a.closed else Band(interpolate(a.x[1:-1], a.y))

    @cached_property
    def observe(self):
        a = self.chain.grid
        return (
            partial(spectral, a.sample_phase.conj())
            if a.closed
            else Band(interpolate(a.y, a.x[1:-1]))
        )


def initialize(op, initial, *, faces=None):
    """Split signed centre samples, taking analytic face samples when supplied.

    Args:
        op: Staggered reference with the target topology.
        initial: Signed distribution on the original cell centres.
        faces: Signed distribution on all per-turn faces including both ends.
    """
    ns = op.n
    shape = (*op.shapes[0][:-5], op.nv, op.shapes[0][-4], ns, *op.shapes[0][-2:])
    if initial.shape != shape:
        raise ValueError(f"Expected signed centre samples of shape {shape}")
    padded = len(op.present) != ns
    even, odd = split(initial)
    if faces is not None:
        if faces.shape != (*shape[:-3], ns + 1, *shape[-2:]):
            raise ValueError("Expected signed face samples including both ends of each turn")
        edge, moving = split(faces)
        ends = edge[..., (0, -1), :, :]
    else:
        if padded:
            rows = interpolate(np.arange(ns) + 0.5, np.array([0, ns]))
            ends = jnp.einsum("ab,...bxy->...axy", rows, even)
            odd = jnp.pad(odd, [(0, 0)] * (odd.ndim - 3) + [(1, 1), (0, 0), (0, 0)])
        values = []
        for chain in op.chains:
            samples = chain.gather(odd, 0)
            cells = samples if chain.grid.closed else samples[..., 1:-1]
            values.append(Sampling(chain).lift(cells))
        moving = op.scatter(values, 1)
    if padded:
        even = jnp.concatenate((ends[..., :1, :, :], even, ends[..., 1:, :, :]), axis=-3)
    return op.project((even, moving))
