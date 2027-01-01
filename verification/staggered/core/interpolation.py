"""Local polynomial stencils and the SBP moment correction."""

import jax
import jax.numpy as jnp
import numpy as np


def interpolate(nodes, targets):
    """Local cubic interpolation, using one-sided rows near open ends."""
    nodes, targets = np.asarray(nodes), np.asarray(targets)
    index = np.clip(np.searchsorted(nodes, targets) - 2, 0, len(nodes) - 4)
    cols = index[:, None] + np.arange(4)
    support = nodes[cols]
    matrix = np.zeros((len(targets), len(nodes)))
    for i in range(4):
        other = np.delete(support, i, axis=1)
        matrix[np.arange(len(targets)), cols[:, i]] = np.prod(
            (targets[:, None] - other) / (support[:, i, None] - other), axis=1
        )
    return matrix


class Band:
    """Apply a banded real matrix along one axis as a sum of shifted copies."""

    def __init__(self, matrix, axis=-1):
        self.axis = axis
        self.size, columns = matrix.shape
        rows, cols = np.nonzero(matrix)
        self.offsets = np.unique(cols - rows)
        self.pad = max(0, -self.offsets.min()), max(0, self.offsets.max() + self.size - columns)
        self.taps = []
        for d in self.offsets:
            i = np.arange(self.size)
            inside = (i + d >= 0) & (i + d < columns)
            taps = np.where(inside, matrix[i, np.clip(i + d, 0, columns - 1)], 0)
            self.taps.append(taps.reshape(-1, *(1,) * (-axis - 1)))

    def __call__(self, x):
        widths = [(0, 0)] * x.ndim
        widths[self.axis] = self.pad
        x = jnp.pad(x, widths)
        starts = self.pad[0] + self.offsets
        return sum(
            c * jax.lax.slice_in_dim(x, i, i + self.size, axis=self.axis)
            for c, i in zip(self.taps, starts, strict=True)
        )


def cubic_pair(a):
    """Match the constant and linear moments of the interpolation and its SBP adjoint."""
    if a.closed:

        def periodic(x, left):
            x = jnp.concatenate((x[..., -left:], x, x[..., : 3 - left]), axis=-1)
            return (9 * (x[..., 1:-2] + x[..., 2:-1]) - (x[..., :-3] + x[..., 3:])) / 16

        return (lambda x: periodic(x, 1)), (lambda x: periodic(x, 2))

    # include the extra endpoint column and the regular stencil tail
    x, y = a.x[:6], a.y[:7]
    cubic = interpolate(a.x[:9], y)[:, :6]
    wc, wf = a.wc[:6].copy(), a.wf[:7].copy()
    wc[4:] = wf[4:] = 1
    centres = np.column_stack((np.ones_like(x), x))
    faces = np.column_stack((np.ones_like(y), y))
    defect = wc[:, None] * centres - cubic.T @ (wf[:, None] * faces)
    u = faces[:4]
    correction = u @ np.linalg.solve(u.T @ (wf[:4, None] * u), defect.T)
    matrix = interpolate(a.x, a.y)
    matrix[:4, :6] += correction
    matrix[-4:, -6:] += correction[::-1, ::-1]
    return Band(matrix), Band(matrix.T)
