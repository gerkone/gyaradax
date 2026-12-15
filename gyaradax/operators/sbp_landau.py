"""Gyroaveraged linearized Landau stiffness on the SBP origin energy box."""

from dataclasses import dataclass

from jax import lax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import ellipe, ellipkm1

from gyaradax.operators.collisions import _collision_pairs


@dataclass
class _Rings:
    v: np.ndarray
    r: np.ndarray
    thermal: float
    weight: np.ndarray
    value: csr_matrix
    gradient: tuple


def _local(rings, tensor, drift):
    block = sum(
        g.T @ h.multiply((rings.weight * tensor[i, j])[:, None])
        for i, g in enumerate(rings.gradient)
        for j, h in enumerate(rings.gradient)
    )
    if drift is not None:
        for g, force in zip(rings.gradient, drift):
            block += g.T @ rings.value.multiply(force[:, None])
    return block.toarray()


def _add_rows(out, stencil, values):
    """Accumulate stencil.T @ values only on rows touched by this tile."""
    rows, indices = np.unique(stencil.indices, return_inverse=True)
    compact = csr_matrix(
        (stencil.data, indices, stencil.indptr), shape=(stencil.shape[0], len(rows))
    )
    out[rows] += compact.T @ values


def _cell_rings(v, r, thermal, mass, gradient_scale, *, gauss):
    """Sample the Maxwellian and mass-scaled derivative at the same physical points.

    Interpolating the two face differences differentiates quadratics exactly.
    At the axis the inner difference is zero by reflection. At an open stencil
    end only the inward face is available, with half the cell measure.
    """
    nv, nr = mass.shape
    i, j = np.nonzero(mass)
    cell = i * nr + j
    nodes = np.array([-1., 1.]) / np.sqrt(3) if gauss else np.zeros(1)
    count = nodes.size**2
    weight = mass[i, j, None] / count
    rows = np.arange(count * len(i))
    cols = np.repeat(cell, count)
    shape = (len(rows), mass.size)
    value = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=shape).tocsr()
    gradients, coordinates = [], []
    for radial, centre, step, node, stride, index, size in (
        (False, v[i], v[1] - v[0], np.repeat(nodes, nodes.size), nr, i, nv),
        (True, r[j], 2 * r[0], np.tile(nodes, nodes.size), 1, j, nr),
    ):
        lo = np.where(index > 0, cell - stride, cell)
        hi = np.where(index + 1 < size, cell + stride, cell)
        left = ((index > 0) | radial) & (mass.ravel()[lo] > 0)
        right = (index + 1 < size) & (mass.ravel()[hi] > 0)
        interior = (left & right)[:, None]
        x = np.where(interior, node, np.where(left, -1., 1.)[:, None])
        offset = x * step / 2
        point = centre[:, None] + offset
        coordinates.append(point.ravel())
        # Convert the supplied midpoint mass to the local Gaussian density and Jacobian.
        factor = np.exp(-offset * (point + centre[:, None]) / thermal**2)
        if radial:
            factor *= point / centre[:, None]
        weight = weight * np.where(interior, factor, (left | right)[:, None] * 0.5)

        indices = np.tile(rows, 3), np.r_[np.repeat(lo, count), cols, np.repeat(hi, count)]
        minus, plus = (x.ravel() - 1) / 2, (x.ravel() + 1) / 2
        slopes = gradient_scale / step * np.r_[minus, -minus - plus, plus]
        gradient = coo_matrix((slopes, indices), shape=shape).tocsr()
        gradient.eliminate_zeros()
        gradients.append(gradient)
        # Integrate the linear derivative from the centre to the quadrature point.
        mid = np.where(interior, x / 2, x).ravel()
        delta = offset.ravel() / (2 * step)
        increment = np.tile(delta, 3) * np.r_[mid - 1, -2 * mid, mid + 1]
        value += coo_matrix((increment, indices), shape=shape).tocsr()
    active = weight.ravel() > 0
    return _Rings(
        coordinates[0][active], coordinates[1][active], thermal, weight.ravel()[active],
        value[active], tuple(g[active] for g in gradients),
    )


def _angular_tensors(a, b, tile):
    """Gyroaverage the Coulomb tensor using complete elliptic integrals."""
    dz = a.v[tile, None] - b.v
    ra, rb = a.r[tile, None], b.r
    product = ra * rb
    base = dz**2 + (ra - rb)**2
    far = dz**2 + (ra + rb)**2
    # The staggered rules avoid the interior self singularity. Omit only
    # coincident nodes (e.g. two collapsed boundary faces) to roundoff.
    distinct = base > (np.finfo(float).eps * 32)**2 * max(a.thermal, b.thermal)**2
    base = np.where(distinct, base, 1.)
    far = np.where(distinct, far, 1.)
    scale = (2 / np.pi) * distinct / np.sqrt(far)
    # For d = |v-v'| the two moments are <1/d> and <1/d^3>.
    mean = scale * ellipkm1(base / far)
    inverse3 = scale * ellipe(1 - base / far) / base
    # Moments of (1-cos theta)/d^3 and sin^2(theta)/d^3.
    d2 = (far + base) / 2
    small = product < 0.01 * d2
    denom = np.where(small, 1., 2 * product)
    versine = (mean - base * inverse3) / denom
    sine2 = 2 * (d2 * mean - far * base * inverse3) / denom**2
    # Near the axis the subtraction loses precision. Expand the angular
    # average of sin^2(theta) (1 - sqrt(x) cos(theta))^(-3/2) at x=0.
    x = (2 * product[small] / d2[small])**2
    series = 1 + x * (15 / 32 + x * (315 / 1024 + x * 15015 / 65536))
    sine2[small] = 0.5 * distinct[small] * series / d2[small]**1.5
    versine[small] = inverse3[small] - product[small] / d2[small] * (2 * inverse3[small] - sine2[small])
    aa, bb, ab = np.empty((3, 2, 2, *dz.shape))
    aa[0, 0] = mean - dz**2 * inverse3
    aa[0, 1] = -dz * ((ra - rb) * inverse3 + rb * versine)
    bb[0, 1] = -dz * ((ra - rb) * inverse3 - ra * versine)
    aa[1, 1] = dz**2 * inverse3 + rb**2 * sine2
    bb[1, 1] = dz**2 * inverse3 + ra**2 * sine2
    ab[1, 1] = dz**2 * (inverse3 - versine) + product * sine2
    bb[0, 0] = ab[0, 0] = aa[0, 0]
    aa[1, 0] = ab[1, 0] = aa[0, 1]
    bb[1, 0] = ab[0, 1] = bb[0, 1]
    return aa, bb, ab


def _pair(a, b, ta, tb, fixed):
    """Integrate diffusion and the fixed-Maxwellian linearization on a pair of rings."""
    wa, wb = a.weight, b.weight
    local_a = np.empty((2, 2, len(wa)))
    drift_a = np.empty((2, len(wa))) if ta != tb else None
    if not fixed:
        local_b = np.zeros((2, 2, len(wb)))
        cross = np.zeros((a.value.shape[1], b.value.shape[1]))
        drift_b = None
        if ta != tb:
            drift_b = np.zeros((2, len(wb)))
            forward = np.zeros_like(cross)
            reverse = np.zeros_like(cross)
    for start in range(0, len(wa), 48):
        tile = slice(start, start + 48)
        aa, bb, ab = _angular_tensors(a, b, tile)
        local_a[:, :, tile] = np.einsum("ijkt,t->ijk", aa, wb)
        if not fixed:
            local_b += np.einsum("ijkt,k->ijt", bb, wa[tile])
            for i, g in enumerate(a.gradient):
                values = sum(
                    (-wa[tile, None] * ab[i, j] * wb) @ h for j, h in enumerate(b.gradient)
                )
                _add_rows(cross, g[tile], values)
        if ta != tb:
            # contract U(w)v = U(w)v' with the slower ring to limit cancellation
            if a.thermal < b.thermal:
                force_a = aa[:, 0] * a.v[tile, None] + aa[:, 1] * a.r[tile, None]
                force_b = ab[0] * a.v[tile, None] + ab[1] * a.r[tile, None]
            else:
                force_a = ab[:, 0] * b.v + ab[:, 1] * b.r
                force_b = bb[:, 0] * b.v + bb[:, 1] * b.r
            weight = (1 / tb - 1 / ta) * wa[tile, None] * wb
            for i in (0, 1):
                fa = force_a[i] * weight
                drift_a[i, tile] = fa.sum(axis=1)
                if not fixed:
                    fb = -force_b[i] * weight
                    drift_b[i] += fb.sum(axis=0)
                    _add_rows(forward, a.gradient[i][tile], fa @ b.value)
                    _add_rows(reverse, a.value[tile], fb @ b.gradient[i])

    first = _local(a, local_a, drift_a)
    if fixed:
        return first, None, None, None
    second = _local(b, local_b, drift_b)
    if ta == tb:
        return first, second, cross, cross.T
    return first, second, cross + forward, (cross + reverse).T


def _parity_blocks(matrix, nv, nr):
    """Average reflected rows and split the columns into even and odd sectors."""
    half = (nv + 1) // 2
    rows = np.arange(len(matrix)).reshape(-1, nv, nr)
    lo = rows[:, :half].ravel()
    hi = rows[:, ::-1][:, :half].ravel()
    direct = (matrix[np.ix_(lo, lo)] + matrix[np.ix_(hi, hi)]) / 2
    mirror = (matrix[np.ix_(lo, hi)] + matrix[np.ix_(hi, lo)]) / 2
    even, odd = direct + mirror, direct - mirror
    if nv % 2:
        # the central node occurs in both halves but has only one even coefficient
        even.reshape(len(lo), -1, half, nr)[:, :, -1] *= 0.5
    return even, odd


def _contract(blocks, x):
    if jnp.iscomplexobj(x):
        columns = jnp.stack((x.real, x.imag), axis=-1).reshape(*x.shape[:-1], -1)
        y = (blocks @ columns).reshape(*x.shape, 2)
        return lax.complex(y[..., 0], y[..., 1])
    return blocks @ x


def apply_landau(h, blocks, *, contract=_contract):
    """Apply the real parity blocks to the normalized origin distribution."""
    nv, nr, ns = h.shape[-3:]
    half = (nv + 1) // 2
    lo = h[..., :half, :, :]
    hi = jnp.flip(h, axis=-3)[..., :half, :, :]
    x = jnp.stack((lo + hi, lo - hi)).reshape(2, -1, ns).transpose(2, 0, 1)
    cells = blocks.shape[0]
    if cells == ns:
        y = contract(blocks, x[..., None])[..., 0]
    else:
        # reflected field-line cells share the matrix, including the spatial weight
        pair = jnp.stack((x[:cells], x[::-1][:cells]), axis=-1)
        result = contract(blocks, pair)
        y = jnp.concatenate((result[..., 0], result[:ns // 2, ..., 1][::-1]))
    even, odd = y.transpose(1, 2, 0).reshape(2, *lo.shape) * 0.5
    upper = jnp.flip((even - odd)[..., :nv // 2, :, :], axis=-3)
    return jnp.concatenate((even + odd, upper), axis=-3)


def landau_blocks(v, mu, bn, particle_weight, cut, measure, params):
    """Assemble weak collision blocks in parallel-velocity parity coordinates.

    Args:
        v: Parallel cell centres in species thermal units.
        mu: Magnetic moment cell centres.
        bn: Magnetic field strength per parallel cell.
        particle_weight: Unit-density uncut Maxwellian quadrature, parallel cell axis last.
        cut: Active fraction of each kinetic cell.
        measure: Spatial quadrature included in the mass.
        params: Kinetic species, collision backgrounds and frequency normalization.

    Returns:
        Even and odd matrices with species, vpar and mu flattened. Store the first
        half of the field line including the centre if reflected inputs coincide.
    """
    perp = np.sqrt(2 * mu)
    dr = 2 * perp[0]
    if dr <= 0 or not np.allclose(perp, (np.arange(len(mu)) + 0.5) * dr, rtol=2e-13, atol=0):
        raise ValueError("sbp_origin collisions require uniform cell-centred vperp")
    background = (params.physics.coll_bg_mas, params.physics.coll_bg_signz, params.physics.coll_bg_tmp,
                  params.physics.coll_bg_de, params.physics.coll_bg_vthrat)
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
    width = n * ((len(v) + 1) // 2) * len(mu)
    # use the origin grid tolerance with zero absolute tolerance to preserve the cut support
    paired = all(
        np.allclose(x, x[..., ::-1], rtol=2e-13, atol=0)
        for x in (bn, measure, particle_weight, cut)
    )
    cells = (len(bn) + 1) // 2 if paired else len(bn)
    result = np.empty((cells, 2, width, width))
    pairs = []
    for a in range(n):
        for b in range(a if evolved_backgrounds else n, len(species)):
            gamma = float(coefficients(species[a], species[b])[0])
            strength = np.sqrt(2) * gamma * species[a][2] ** 2 / species[b][3]
            pairs.append((a, b, strength))
    for s, field in enumerate(bn[:cells]):
        r = perp * np.sqrt(field)
        midpoint, gauss = [], []
        for a, (m, _, t, density, _) in enumerate(species):
            thermal = np.sqrt(2 * t / m)
            weight = density * particle_weight[:, :, s]
            if a < n:
                weight = weight * cut[:, :, s]
            args = (v * thermal, r * thermal, thermal, weight, 1 / m)
            midpoint.append(_cell_rings(*args, gauss=False))
            gauss.append(_cell_rings(*args, gauss=True))
        matrix = np.zeros((n * count, n * count))
        if evolved_backgrounds:
            # factor out n_a^2 / (m_a^2 c_a^3) from the common self interaction
            args = (v, r, 1., particle_weight[:, :, s] * cut[:, :, s], 1.)
            left = _cell_rings(*args, gauss=False)
            right = _cell_rings(*args, gauss=True)
            self_block = sum(_pair(left, right, 1., 1., False)) / 2
        for a, b, strength in pairs:
            p = slice(a * count, (a + 1) * count)
            q = slice(b * count, (b + 1) * count)
            if a == b:
                m, _, _, density, _ = species[a]
                scale = (density / m)**2 / midpoint[a].thermal**3
                matrix[p, p] += measure[s] * strength * scale * self_block
                continue
            # Resolve the physically wider cells with the two-point rule.
            # Average both assignments for distinct species at equal thermal speed.
            ca, cb = midpoint[a].thermal, midpoint[b].thermal
            rules = [(gauss[a], midpoint[b])] if ca > cb else [(midpoint[a], gauss[b])]
            if ca == cb:
                rules.append((gauss[a], midpoint[b]))
            factor = measure[s] * strength / len(rules)
            for first, second in rules:
                aa, bb, ab, ba = _pair(first, second, species[a][2], species[b][2], b >= n)
                matrix[p, p] += factor * aa
                if b < n:
                    matrix[q, q] += factor * bb
                    matrix[p, q] += factor * ab
                    matrix[q, p] += factor * ba
        result[s] = _parity_blocks(matrix, len(v), len(mu))
    return result
