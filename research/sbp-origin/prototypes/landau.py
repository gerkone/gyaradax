"""Gyrotropic linearized Landau stiffness at one spatial point, T = 1.

NumPy evaluates the ring kernels. SciPy sparse arrays assemble local gradients.
All velocities and masses use the same physical units for every species.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags


AXIS = False
COARSE_CUTOFF = False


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
    cell: tuple = (0.0, 0.0)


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
    ids, nodes, slopes, volumes, places = [], [], [], [], []
    for i, j in zip(*np.nonzero(active)):
        for sv in (-1, 1):
            for sr in (-1, 1):
                k, l = i + sv, j + sr
                if not (0 <= k < len(v) and active[k, j]):
                    continue
                if 0 <= l < len(r) and active[i, l]:
                    ids.append(min(i, k) * len(r) + min(j, l) + 1)
                    nodes.append((index[i, j], index[k, j], index[i, l]))
                    slopes.append((sv / dv, sr / dr))
                    places.append((v[min(i, k)] + dv / 2, r[min(j, l)] + dr / 2))
                    volumes.append(fraction[i, j] / 4 * 2 * np.pi * places[-1][1] * dv * dr)
                elif AXIS and l == -1:
                    # axis ring: zero radial gradient by symmetry, dual area pi (dr/2)^2
                    ids.append(min(i, k) * len(r))
                    nodes.append((index[i, j], index[k, j], index[i, j]))
                    slopes.append((sv / dv, 0.0))
                    places.append((v[min(i, k)] + dv / 2, 0.0))
                    volumes.append(fraction[i, j] / 2 * np.pi * (dr / 2) ** 2 * dv)
    if not ids:
        raise ValueError("no complete velocity corners")
    rings, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    ring_v, ring_r = np.asarray(places)[first].T

    zz, rr = np.asarray(places).T
    weight = density * (mass / (2 * np.pi))**1.5 * np.exp(-mass * (zz*zz + rr*rr) / 2) * np.asarray(volumes)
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
                   ring_v, ring_r, min(dv, dr), weight, inverse, tuple(gradients), tuple(means), (dv, dr))


def _subpoints(s, rings, sub):
    """Sub-cell points of each ring's dual cell, weighted by F r and normalized per ring."""
    o = (np.arange(sub) + 0.5) / sub - 0.5
    ov, orr = (x.ravel() for x in np.meshgrid(o * s.cell[0], o * s.cell[1], indexing="ij"))
    v = s.ring_v[rings, None] + ov
    r = s.ring_r[rings, None] + orr
    axis = s.ring_r[rings] == 0
    r[axis] = (orr / s.cell[1] + 0.5) * s.cell[1] / 2
    q = r * np.exp(-s.mass * (v * v + r * r) / 2)
    return v, r, q / q.sum(axis=1, keepdims=True)


def refined_tensors(a, b, tile, angles, sub, cutoff):
    """Ring-basis blocks of the gyroaveraged Landau tensor, averaged over both dual cells.

    The averaged 3D tensor is projected off the nominal ring separation at every angle,
    so U(w) w = 0 holds exactly for the ring coordinates used by the bracket.
    """
    va, ra, qa = _subpoints(a, np.arange(len(a.ring_v))[tile], sub)
    vb, rb, qb = _subpoints(b, np.arange(len(b.ring_v)), sub)
    za, zb = a.ring_v[tile, None], b.ring_v[None, :]
    Ra, Rb = a.ring_r[tile, None], b.ring_r[None, :]
    weight = qa[:, None, :, None] * qb[None, :, None, :]
    dz = va[:, None, :, None] - vb[None, :, None, :]
    shape = (len(za), len(vb))
    aa, bb, ab = np.zeros((3, 2, 2, *shape))
    for theta in (np.arange(angles) + 0.5) * np.pi / angles:
        c, s_ = np.cos(theta), np.sin(theta)
        wx = ra[:, None, :, None] - rb[None, :, None, :] * c
        wy = -rb[None, :, None, :] * s_ + 0 * wx
        w2 = dz**2 + wx**2 + wy**2
        f = weight / np.maximum(w2, cutoff**2) ** 1.5
        T = {}
        for key, val in (("zz", w2 - dz**2), ("zx", -dz * wx), ("zy", -dz * wy),
                         ("xx", w2 - wx**2), ("xy", -wx * wy), ("yy", w2 - wy**2)):
            T[key] = (val * f).sum(axis=(2, 3))
        n = np.stack(np.broadcast_arrays(za - zb, Ra - Rb * c, -Rb * s_ + 0 * za))
        length = np.linalg.norm(n, axis=0)
        # coincident axis rings have identical brackets, so their term vanishes
        n = n / np.where(length > 0, length, 1)
        M = np.array([[T["zz"], T["zx"], T["zy"]], [T["zx"], T["xx"], T["xy"]],
                      [T["zy"], T["xy"], T["yy"]]])
        Mn = np.einsum("ij...,j...->i...", M, n)
        nMn = np.einsum("i...,i...->...", n, Mn)
        M = (M - n[:, None] * Mn[None] - Mn[:, None] * n[None]
             + n[:, None] * n[None] * nMn)
        M = M * (length > 0)
        eb = np.array([0.0, c, s_])
        Meb = np.einsum("ij...,j->i...", M, eb)
        aa[0, 0] += M[0, 0]
        aa[0, 1] += M[0, 1]
        aa[1, 1] += M[1, 1]
        bb[0, 1] += Meb[0]
        bb[1, 1] += np.einsum("i...,i->...", Meb, eb)
        ab[1, 1] += Meb[1]
    bb[0, 0] = ab[0, 0] = aa[0, 0]
    aa[1, 0] = ab[1, 0] = aa[0, 1]
    bb[1, 0] = ab[0, 1] = bb[0, 1]
    return aa / angles, bb / angles, ab / angles


def pair_stiffness(a, b, angles, self_pair, sub=1):
    """Return two local blocks and the signed cross block before pair counting."""
    wa, wb = [np.bincount(s.ring_index, weights=s.corner_weight) for s in (a, b)]
    local_a = np.zeros((2, 2, len(wa)))
    local_b = np.zeros((2, 2, len(wb)))
    cross = np.zeros((len(a.v), len(b.v)))
    # Midpoint angles avoid sampling zero separation. A bounded kernel also
    # controls the coincident-ring integral as angular resolution increases.
    cutoff = (max if COARSE_CUTOFF else min)(a.width, b.width) / 2
    for start in range(0, len(wa), 48):
        tile = slice(start, start + 48)
        if sub > 1:
            aa, bb, ab = refined_tensors(a, b, tile, angles, sub, cutoff / sub)
        else:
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


def assemble(species, coupling, angles=32, sub=1):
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
            pair = pair_stiffness(a, species[j], angles, i == j, sub)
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
