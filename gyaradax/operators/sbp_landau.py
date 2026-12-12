"""Gyroaveraged linearized Landau stiffness on the SBP origin energy box."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from gyaradax.operators.collisions import _collision_pairs

ANGLE_NODES, ANGLE_WEIGHTS = np.polynomial.legendre.leggauss(16)
COARSE_CELL_CUTOFF_FRACTION = 0.5


@dataclass
class _Rings:
    v: np.ndarray
    r: np.ndarray
    width: float
    weight: np.ndarray
    corner_weight: np.ndarray
    ring_index: np.ndarray
    value: csr_matrix
    gradient: tuple
    mean_gradient: tuple


def _rings(v, r, width, mass, gradient_scale):
    """Build corner gradients and their mass-weighted means on each ring."""
    nv, nr = mass.shape
    cell = np.arange(mass.size).reshape(mass.shape)
    nodes, slopes, ids = [], [], []
    for sv in (-1, 1):
        for sr in (-1, 1):
            face, band = np.indices((nv - 1, nr - (sr > 0)))
            band += sr > 0
            i = face + (sv < 0)
            j = band - (sr > 0)
            # the reflected radial neighbour on the axis has the originating cell value
            neighbour = np.maximum(j + sr, 0)
            valid = (mass[i, j] > 0) & (mass[i + sv, j] > 0) & (mass[i, neighbour] > 0)
            i, j, neighbour = i[valid], j[valid], neighbour[valid]
            nodes.append([cell[i, j], cell[i + sv, j], cell[i, neighbour]])
            radial_slope = np.divide(
                gradient_scale, r[neighbour] - r[j], out=np.zeros(len(j)), where=neighbour != j
            )
            slopes.append([gradient_scale / (v[i + sv] - v[i]), radial_slope])
            ids.append((face * nr + band)[valid])
    cells, axial, radial = np.concatenate(nodes, axis=1)
    rings, inverse = np.unique(np.concatenate(ids), return_inverse=True)
    i, j = np.divmod(rings, nr)
    weight = mass.ravel()[cells] / 4
    total = np.bincount(inverse, weights=weight)
    rows = np.arange(len(cells))
    mean = coo_matrix(
        (weight / total[inverse], (inverse, rows)), shape=(len(total), len(rows))
    ).tocsr()
    gradients = tuple(
        coo_matrix(
            (np.r_[-slope, slope], (np.tile(rows, 2), np.r_[cells, neighbour])),
            shape=(len(rows), mass.size),
        ).tocsr()
        for slope, neighbour in zip(np.concatenate(slopes, axis=1), (axial, radial))
    )
    return _Rings(
        (v[i] + v[i + 1]) / 2,
        np.r_[0.0, (r[:-1] + r[1:]) / 2][j],
        width,
        total,
        weight,
        inverse,
        mean @ coo_matrix(
            (np.full(3 * len(rows), 1 / 3), (np.tile(rows, 3), np.r_[cells, axial, radial])),
            shape=(len(rows), mass.size),
        ).tocsr(),
        gradients,
        tuple(mean @ g for g in gradients),
    )


def _local(rings, tensor):
    block = sum(
        g.T @ h.multiply((rings.corner_weight * tensor[i, j])[:, None])
        for i, g in enumerate(rings.gradient)
        for j, h in enumerate(rings.gradient)
    )
    return block.toarray()


def _angular_tensors(a, b, tile, cutoff):
    """Project the gyroaveraged Landau tensor onto the two ring bases."""
    dz = a.v[tile, None] - b.v
    ra, rb = a.r[tile, None], b.r
    shape = dz.shape
    aa, bb, ab = np.zeros((3, 2, 2, *shape))
    product = ra * rb
    base = dz**2 + (ra - rb)**2
    crossing = np.divide(cutoff**2 - base, 4 * product, out=np.zeros_like(base), where=product > 0)
    split = 2 * np.arcsin(np.sqrt(np.clip(crossing, 0, 1)))
    scale = np.sqrt(np.divide(np.maximum(base, cutoff**2), product,
                              out=np.full_like(base, np.pi**2), where=product > 0))

    def accumulate(theta, weight):
        c, s = np.cos(theta), np.sin(theta)
        versine = 2 * np.sin(theta / 2)**2
        ar, br = (ra - rb) + rb * versine, (ra - rb) - ra * versine
        perp2 = (ra - rb)**2 + 2 * product * versine
        factor = weight / (np.pi * np.maximum(dz**2 + perp2, cutoff**2)**1.5)
        # project onto the parallel and radial basis at each gyroangle
        aa[0, 0] += perp2 * factor
        aa[0, 1] -= dz * ar * factor
        aa[1, 1] += (dz**2 + (rb * s) ** 2) * factor
        bb[0, 1] -= dz * br * factor
        bb[1, 1] += (dz**2 + (ra * s) ** 2) * factor
        ab[1, 1] += (dz**2 * c + ra * rb * s * s) * factor
    if np.any(split):
        for node, weight in zip(ANGLE_NODES, ANGLE_WEIGHTS):
            accumulate(split * ((1 + node) / 2), weight * split / 2)
    # the hyperbolic coordinate resolves the near-ring peak at every cutoff
    start, stop = np.arcsinh(split / scale), np.arcsinh(np.pi / scale)
    panels = np.maximum(1, np.ceil((stop - start) / 4).astype(int))
    half = (stop - start) / (2 * panels)
    for panel in range(panels.max()):
        for node, weight in zip(ANGLE_NODES, ANGLE_WEIGHTS):
            t = start + (2 * np.minimum(panel, panels - 1) + 1 + node) * half
            accumulate(scale * np.sinh(t), (panel < panels) * weight * half * scale * np.cosh(t))
    bb[0, 0] = ab[0, 0] = aa[0, 0]
    aa[1, 0] = ab[1, 0] = aa[0, 1]
    bb[1, 0] = ab[0, 1] = bb[0, 1]
    return aa, bb, ab


def _pair(a, b, ta, tb, fixed):
    """Integrate diffusion and the fixed-Maxwellian linearization on a pair of rings."""
    wa, wb = a.weight, b.weight
    local_a = np.zeros((2, 2, len(wa)))
    local_b = np.zeros((2, 2, len(wb)))
    cross = np.zeros((a.gradient[0].shape[1], b.gradient[0].shape[1]))
    forward_drift = np.zeros_like(cross)
    reverse = np.zeros_like(cross.T)
    drift_a = np.zeros((cross.shape[0], cross.shape[0]))
    drift_b = np.zeros((cross.shape[1], cross.shape[1]))
    cutoff = max(a.width, b.width) * COARSE_CELL_CUTOFF_FRACTION
    for start in range(0, len(wa), 48):
        tile = slice(start, start + 48)
        aa, bb, ab = _angular_tensors(a, b, tile, cutoff)
        local_a[:, :, tile] = aa @ wb
        if not fixed:
            local_b += bb.transpose(0, 1, 3, 2) @ wa[tile]
            for i in (0, 1):
                for j in (0, 1):
                    kernel = -wa[tile, None] * ab[i, j] * wb
                    cross += a.mean_gradient[i][tile].T @ (kernel @ b.mean_gradient[j])
        if ta != tb:
            # U(w)v' = U(w)v, so contract with the slower ring to limit cancellation
            if a.width < b.width:
                force_a = aa[:, 0] * a.v[tile, None] + aa[:, 1] * a.r[tile, None]
                force_b = ab[0] * a.v[tile, None] + ab[1] * a.r[tile, None]
            else:
                force_a = ab[:, 0] * b.v + ab[:, 1] * b.r
                force_b = bb[:, 0] * b.v + bb[:, 1] * b.r
            for i in (0, 1):
                fa = force_a[i] * ((1 / tb - 1 / ta) * wa[tile, None] * wb)
                ga = a.mean_gradient[i][tile]
                drift_a += (ga.T @ a.value[tile].multiply(fa.sum(axis=1)[:, None])).toarray()
                if not fixed:
                    fb = force_b[i] * ((1 / ta - 1 / tb) * wa[tile, None] * wb)
                    gb = b.mean_gradient[i]
                    forward_drift += ga.T @ (fa @ b.value)
                    reverse += gb.T @ (fb.T @ a.value[tile])
                    drift_b += (gb.T @ b.value.multiply(fb.sum(axis=0)[:, None])).toarray()

    first = _local(a, local_a[:, :, a.ring_index]) + drift_a
    if fixed:
        return first, None, None, None
    second = _local(b, local_b[:, :, b.ring_index]) + drift_b
    return first, second, cross + forward_drift, cross.T + reverse


def landau_stiffness(v, mu, bn, particle_weight, cut, measure, params):
    """Assemble dense weak collision blocks in species, parallel and radial speed order.

    Args:
        v: Parallel cell centres in species thermal units.
        mu: Magnetic moment cell centres.
        bn: Magnetic field strength per parallel cell.
        particle_weight: Unit-density uncut Maxwellian quadrature, parallel cell axis last.
        cut: Active fraction of each kinetic cell.
        measure: Spatial quadrature included in the mass.
        params: Kinetic species, collision backgrounds and frequency normalization.

    Returns:
        One weak stiffness matrix per parallel cell, including inactive nodes.
    """
    perp = np.sqrt(2 * mu)
    dr = 2 * perp[0]
    if dr <= 0 or not np.allclose(perp, (np.arange(len(mu)) + 0.5) * dr, rtol=2e-13, atol=0):
        raise ValueError("sbp_origin collisions require uniform cell-centred vperp")
    background = (params.coll_bg_mas, params.coll_bg_signz, params.coll_bg_tmp,
                  params.coll_bg_de, params.coll_bg_vthrat)
    if any(column is not None for column in background):
        columns = [np.atleast_1d(column) for column in background]
        if any(col.shape != columns[0].shape or col.ndim != 1 or col.dtype == object
               for col in columns) or not columns[0].size:
            raise ValueError("Landau collision background arrays must have matching lengths")
        m, z, t, d, speed = columns
        if not (np.all(np.isfinite(columns)) and np.all(m > 0) and np.all(z != 0)
                and np.all(t > 0) and np.all(d > 0) and np.all(speed > 0)):
            raise ValueError("Invalid Landau collision background species")
    targets, backgrounds, coefficients = _collision_pairs(params)
    species = list(zip(*map(np.asarray, targets), strict=True))
    fixed = list(zip(*map(np.asarray, backgrounds), strict=True))
    n = len(species)
    evolved_backgrounds = 0
    for target in species:
        match = next((i for i, bg in enumerate(fixed) if bg[:4] == target[:4]), None)
        if match is not None:
            fixed.pop(match)
            evolved_backgrounds += 1
    if 0 < evolved_backgrounds < n:
        raise ValueError("Landau collision background list gives nonreciprocal evolved pairs")
    species.extend(fixed)
    count = len(v) * len(mu)
    result = np.zeros((len(bn), n * count, n * count))
    pairs = []
    for a in range(n):
        for b in range(a if evolved_backgrounds else n, len(species)):
            gamma = float(coefficients(species[a], species[b])[0])
            strength = np.sqrt(2) * gamma * species[a][2] ** 2 / species[b][3]
            pairs.append((a, b, strength))
    for s, field in enumerate(bn):
        r = perp * np.sqrt(field)
        width = min(v[1] - v[0], dr * np.sqrt(field))
        rings = []
        for a, (m, _, t, density, _) in enumerate(species):
            thermal = np.sqrt(2 * t / m)
            weight = density * particle_weight[:, :, s]
            if a < n:
                weight = weight * cut[:, :, s]
            rings.append(_rings(v * thermal, r * thermal, width * thermal, weight, 1 / m))
        for a, b, strength in pairs:
            p = slice(a * count, (a + 1) * count)
            q = slice(b * count, (b + 1) * count)
            factor = measure[s] * strength
            aa, bb, ab, ba = _pair(rings[a], rings[b], species[a][2], species[b][2], b >= n)
            if a == b:
                result[s, p, p] += (factor / 2) * (aa + bb + ab + ba)
            else:
                result[s, p, p] += factor * aa
                if b < n:
                    result[s, q, q] += factor * bb
                    result[s, p, q] += factor * ab
                    result[s, q, p] += factor * ba
    return result
