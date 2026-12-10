"""Gyrotropic linearized Landau stiffness at one spatial point, T = 1.

NumPy evaluates the ring kernels. SciPy sparse arrays assemble local gradients.
All velocities and masses use the same physical units for every species.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags


@dataclass
class Species:
    mass: float
    v: np.ndarray
    r: np.ndarray
    weight: np.ndarray
    ring_v: np.ndarray
    ring_r: np.ndarray
    width: float
    corner_weight: np.ndarray
    ring_index: np.ndarray
    gradient: tuple
    mean_gradient: tuple


def species_grid(mass, density, v, r, fraction=None):
    """Uniform cell-centred cylindrical mesh, optional SBP cut-volume fractions."""
    v, r = np.asarray(v), np.asarray(r)
    if v.ndim != 1 or r.ndim != 1 or min(len(v), len(r)) < 2:
        raise ValueError("each velocity axis needs at least two cells")
    dv, dr = v[1] - v[0], r[1] - r[0]
    if not (mass > 0 and density > 0 and dv > 0 and dr > 0
            and np.allclose(np.diff(v), dv) and np.allclose(np.diff(r), dr)
            and np.isclose(r[0], dr / 2)):
        raise ValueError("expected physical cell-centred cylindrical grid and positive species data")
    z, radius = np.meshgrid(v, r, indexing="ij")
    fraction = np.ones_like(z) if fraction is None else np.asarray(fraction)
    if fraction.shape != z.shape or np.any(~np.isfinite(fraction)) or np.any(fraction < 0):
        raise ValueError("invalid cut-volume weights")
    active = fraction > 0
    index = np.full(z.shape, -1)
    index[active] = np.arange(active.sum())

    def cell_mass(z, radius):
        return (density * (mass / (2 * np.pi))**1.5 * np.exp(-mass * (z*z + radius*radius) / 2)
                * (2 * np.pi * radius * dv * dr))

    # Each complete L stencil evaluates the gradient of energy exactly at
    # its ring. Group by ring for the nonlocal part, retaining the four
    # individual corner gradients for the local quadratic form.
    ids, nodes, slopes, volumes = [], [], [], []
    for i, j in zip(*np.nonzero(active)):
        for sv in (-1, 1):
            for sr in (-1, 1):
                k, l = i + sv, j + sr
                if 0 <= k < len(v) and 0 <= l < len(r) and active[k, j] and active[i, l]:
                    ids.append(min(i, k) * (len(r) - 1) + min(j, l))
                    nodes.append((index[i, j], index[k, j], index[i, l]))
                    slopes.append((sv / dv, sr / dr))
                    volumes.append(fraction[i, j] / 4)
    if not ids:
        raise ValueError("no complete velocity corners")
    rings, inverse = np.unique(ids, return_inverse=True)
    i, j = np.divmod(rings, len(r) - 1)
    ring_v, ring_r = v[i] + dv / 2, r[j] + dr / 2
    weight = cell_mass(ring_v, ring_r)[inverse] * volumes
    nodes, slopes = np.asarray(nodes), np.asarray(slopes)
    if np.unique(nodes).size != active.sum():
        raise ValueError("cut mesh contains an active cell without a complete corner")
    rows = np.arange(len(ids))
    gradients = []
    means = []
    ring_sum = np.bincount(inverse, weights=weight)
    average = coo_matrix((weight / ring_sum[inverse], (inverse, rows)),
                         shape=(len(rings), len(rows))).tocsr()
    for axis in (0, 1):
        gradient = coo_matrix((np.r_[-slopes[:, axis], slopes[:, axis]],
                               (np.tile(rows, 2), np.r_[nodes[:, 0], nodes[:, axis + 1]])),
                              shape=(len(rows), active.sum())).tocsr() / mass
        gradients.append(gradient)
        means.append(average @ gradient)
    return Species(mass, z[active], radius[active], (cell_mass(z, radius)*fraction)[active],
                   ring_v, ring_r, min(dv, dr), weight, inverse, tuple(gradients), tuple(means))


def pair_stiffness(a, b, angles, self_pair):
    """Return two local blocks and the signed cross block before pair counting."""
    wa, wb = [np.bincount(s.ring_index, weights=s.corner_weight) for s in (a, b)]
    local_a = np.zeros((2, 2, len(wa)))
    local_b = np.zeros((2, 2, len(wb)))
    cross = np.zeros((len(a.v), len(b.v)))
    # Midpoint angles avoid sampling zero separation. A bounded kernel also
    # controls the coincident-ring integral as angular resolution increases.
    cutoff = min(a.width, b.width) / 2
    for start in range(0, len(wa), 48):
        tile = slice(start, start + 48)
        dz = a.ring_v[tile, None] - b.ring_v
        ra, rb = a.ring_r[tile, None], b.ring_r
        shape = dz.shape
        aa, bb, ab = np.zeros((3, 2, 2, *shape))
        for theta in (np.arange(angles) + 0.5) * np.pi / angles:
            c, s = np.cos(theta), np.sin(theta)
            ar, br = ra - rb*c, ra*c - rb
            perp2 = (ra-rb)**2 + 2*ra*rb*(1-c)
            dist2 = dz**2 + perp2
            factor = 1 / (angles * np.maximum(dist2, cutoff**2)**1.5)
            # Components of A_i^T (|w|^2 I - ww^T) A_j.
            zz = perp2 * factor
            aa[0, 0] += zz
            aa[0, 1] -= dz * ar * factor
            aa[1, 1] += (dz**2 + (rb*s)**2) * factor
            bb[0, 1] -= dz * br * factor
            bb[1, 1] += (dz**2 + (ra*s)**2) * factor
            ab[1, 1] += (dz**2*c + ra*rb*s*s) * factor
        bb[0, 0] = ab[0, 0] = aa[0, 0]
        aa[1, 0] = ab[1, 0] = aa[0, 1]
        bb[1, 0] = ab[0, 1] = bb[0, 1]
        local_a[:, :, tile] = aa @ wb
        local_b += bb.transpose(0, 1, 3, 2) @ wa[tile]
        for i in (0, 1):
            for j in (0, 1):
                kernel = -wa[tile, None] * ab[i, j] * wb
                cross += a.mean_gradient[i][tile].T @ (kernel @ b.mean_gradient[j])

    def local(s, tensor):
        return sum(s.gradient[i].T @ diags(s.corner_weight * tensor[i, j, s.ring_index])
                   @ s.gradient[j] for i in (0, 1) for j in (0, 1)).toarray()

    first, second = local(a, local_a), local(b, local_b)
    if self_pair:
        return (first + second + cross + cross.T) / 2
    return first, second, cross


def assemble(species, coupling, angles=32):
    """K >= 0 in M dh/dt = -K h. coupling contains symmetric physical pair factors."""
    coupling = np.asarray(coupling)
    n = len(species)
    if (coupling.shape != (n, n) or not np.array_equal(coupling, coupling.T)
            or np.any(coupling < 0) or not np.all(np.isfinite(coupling)) or angles < 1):
        raise ValueError("expected nonnegative symmetric pair factors and positive angle count")
    offsets = np.r_[0, np.cumsum([len(s.v) for s in species])]
    blocks = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
    matrix = np.zeros((offsets[-1], offsets[-1]))
    for i, a in enumerate(species):
        for j in range(i, n):
            factor = coupling[i, j]
            if factor == 0:
                continue
            pair = pair_stiffness(a, species[j], angles, i == j)
            p, q = blocks[i], blocks[j]
            if i == j:
                matrix[p, p] += factor * pair
            else:
                first, second, cross = pair
                matrix[p, p] += factor * first
                matrix[q, q] += factor * second
                matrix[p, q] += factor * cross
                matrix[q, p] += factor * cross.T
    return matrix
