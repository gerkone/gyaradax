"""Charge-conserving periodic SBP orbit for the Fourier origin."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax import sharding
from gyaradax.core.sbp import OriginFactors
from gyaradax.operators.sbp_curvature import curvature_weights
from gyaradax.operators.sbp_landau import apply_landau, landau_blocks
from gyaradax.operators.sbp_parallel import _derivative, _parallel_stencil, block_weights


def _energy_box(v, mu, bn, dv, intvp):
    """Match the lower-face Maxwellian current primitive across a magnetic surface."""
    # beyond this speed the gaussian rounds to zero even at zero magnetic moment
    last_speed = np.sqrt(np.log(2.0) - np.log(np.nextafter(0.0, 1.0)))
    count = max(0, int(np.ceil((last_speed + v[0]) / dv)))
    exterior = v[0] - dv * np.arange(1, count + 1)
    alpha = intvp * v * np.exp(-(v**2) - 2 * mu * bn[:, None])
    tail = (dv * exterior * np.exp(-(exterior**2) - 2 * mu * bn[:, None])).sum(axis=1)
    reference = tail[np.argmin(bn)]
    theta = np.zeros_like(alpha)
    for i, row in enumerate(alpha):
        for k in range(len(v) // 2):
            fraction = 1 - (reference - (tail[i] + row[:k].sum())) / row[k]
            if 0 <= fraction <= 1:
                end = len(v) - 1 - k
                theta[i, k + 1 : end] = 1
                # merging needs a distinct inner pair with nonzero current
                if fraction < 0.5 and end - k > 2:
                    theta[i, k + 1] = theta[i, end - 1] = 1 + fraction * row[k] / row[k + 1]
                else:
                    theta[i, k] = theta[i, end] = fraction
                break
        else:
            raise ValueError(f"No SBP energy-box cut at parallel cell {i}, mu={mu}")
    return theta


def _velocity_bands(current, lo, hi):
    """Build the first two upper diagonals of the skew velocity primitive.

    Current vanishes outside each closed interval, so its prefix sum agrees
    with a sum starting at the lower edge. Keep only links whose endpoints
    lie in the interval. Skew symmetry supplies the two lower diagonals.
    """
    k = np.arange(current.shape[-3])[:, None, None]
    h = np.cumsum(current, axis=-3)
    second = np.where((lo <= k) & (k + 2 <= hi), -(h + np.roll(h, -1, axis=-3)) / 12, 0)
    first = np.where((lo <= k) & (k < hi), h - second - np.roll(second, 1, axis=-3), 0)
    return np.moveaxis(first, -3, -1), np.moveaxis(second, -3, -1)


def _velocity_flux(x, first, second):
    """Apply the two upper bands and their negative transposes along velocity."""
    first = jnp.moveaxis(first, -1, -3)
    second = jnp.moveaxis(second, -1, -3)
    return (
        first * jnp.roll(x, -1, axis=-3)
        + second * jnp.roll(x, -2, axis=-3)
        - jnp.roll(first * x, 1, axis=-3)
        - jnp.roll(second * x, 2, axis=-3)
    )


def _plane(value, shape):
    """Broadcast a stage coefficient to the origin phase-space grid."""
    return np.broadcast_to(np.asarray(value), shape + (1, 1))[..., 0, 0]


def precompute_sbp_origin(geometry, params, coeff, *, curvature_weight=None):
    """Build the cut velocity box and periodic orbit on the concrete run grid.

    Args:
        geometry: Geometry and quadrature for one flux tube.
        params: SBP run parameters.
        coeff: Linear stage coefficients (``fmaxwl``, ``upar``, ``abs_dum2_par``,
            ``abs_dum2_vp``), so the origin shares the stage's Maxwellian, streaming
            speed and dissipation speeds.
        curvature_weight: Explicit scalar row weights for curvature of the energy variable.
            Omit to use the configured parallel damping of f.

    Returns:
        Origin coefficients in (vpar, mu, s) order and two upper bands in
        (mu, s, vpar) order. Kinetic runs have a leading species axis.
    """
    kx, ky = np.ravel(geometry["kxrh"]), np.ravel(geometry["krho"])
    xs, ys = np.flatnonzero(kx == 0), np.flatnonzero(abs(ky) < 1e-10)
    if not len(xs) or not len(ys):
        return None
    v, mu, bn, ffun, intvp, intmu = (
        np.ravel(geometry[k]) for k in ("vpgr", "mugr", "bn", "ffun", "intvp", "intmu")
    )
    ns, nv = len(bn), len(v)
    params.validate_origin_grid(ns)
    dv = float(geometry["dvp"])
    centres = (np.arange(nv) - (nv - 1) / 2) * dv
    if (
        nv < 2
        or dv <= 0
        or not np.allclose(v, centres, rtol=2e-13, atol=8 * np.finfo(float).eps * dv)
    ):
        raise ValueError("The SBP origin requires a symmetric, cell-centred vpar grid")
    if not np.allclose(intvp, intvp[::-1], rtol=2e-13, atol=0):
        raise ValueError("The SBP origin requires symmetric vpar quadrature")
    if not np.isfinite(params.numerics.disp_vp) or params.numerics.disp_vp < 0:
        raise ValueError("The SBP origin requires finite nonnegative disp_vp")
    norm = float(geometry["sgr_dist"]) * block_weights(ns)
    link = np.zeros((1, 1), dtype=np.int32)
    periodic = _parallel_stencil(norm, link, link)
    derivative = _derivative(np.eye(ns)[:, :, None, None], periodic)[:, :, 0, 0].T
    theta = np.stack([_energy_box(v, m, bn, dv, intvp) for m in mu]).transpose(2, 0, 1)
    species_shape = () if params.physics.adiabatic_electrons else (len(params.physics.mas),)
    shape = (*species_shape, nv, len(mu), ns)
    density, temperature, charge = (
        np.asarray(value).reshape(*species_shape, 1, 1, 1)
        for value in (params.physics.de, params.physics.tmp, params.physics.signz)
    )
    u = charge / temperature
    fm = _plane(coeff.species.fmaxwl, shape)
    quadrature = density * intvp[:, None, None] * intmu[:, None]
    kinetic_mass = temperature * quadrature / (np.abs(ffun) * fm)
    mass = kinetic_mass * norm * fm**2 * theta
    # the stage stores the streaming coefficient with right-hand-side sign
    speed = -_plane(coeff.species.upar, shape)
    current = mass * speed / norm
    active = theta > 0
    if not active.any(axis=0).all():
        raise ValueError("The SBP energy box contains an empty velocity interval")
    lo = active.argmax(axis=0)
    hi = nv - 1 - active[::-1].argmax(axis=0)
    edge = np.clip(np.arange(nv)[:, None, None], lo, hi)
    first, second = _velocity_bands(current, lo, hi)

    abs_vp = _plane(coeff.species.abs_dum2_vp, shape)
    measure = norm / (bn * np.abs(ffun))
    ix, iy = xs[0], ys[0]
    velocity_weight = mass * params.numerics.disp_vp * abs_vp / (12 * dv)
    s = norm[:, None] * np.asarray(derivative)
    cell_axes = tuple(range(mass.ndim - 1))
    field = {}
    charge_direction = u
    if params.physics.nlbpar:
        # The normalized gyroaverage 2 J1(x) / x tends to one.
        zeta = active * (2 * mu[:, None])
        pressure = mass * zeta
        # convert the cell mass to the local velocity quadrature in pressure balance
        coupling = float(params.physics.beta) / (2 * measure)
        kappa = coupling / (1 + coupling * (pressure * zeta).sum(axis=cell_axes))
        field = dict(zeta=zeta, pressure=pressure, kappa=kappa, coupling=coupling)
        charge_direction = u + zeta * coupling * (pressure * u).sum(axis=cell_axes)
    if curvature_weight is None:
        abs_par = _plane(coeff.species.abs_dum2_par, shape)
        parallel_weight = params.numerics.parallel_disp / 12 * kinetic_mass * abs_par * active
    else:
        weight = curvature_weights(curvature_weight, (ns, len(kx), len(ky)))[:, ix, iy]
        shared = np.minimum(theta, np.minimum(np.roll(theta, 1, -1), np.roll(theta, -1, -1)))
        parallel_weight = kinetic_mass * fm**2 * shared
        field["curvature_weight"] = weight
        row_direction = u
        if params.physics.nlbpar:
            row_coupling = norm * coupling
            row_shift = row_coupling * (parallel_weight * zeta * u).sum(axis=cell_axes)
            row_direction = u + zeta * row_shift
            field.update(row_coupling=row_coupling, row_shift=row_shift)
        field["row_charge_norm"] = (parallel_weight * u * row_direction).sum(axis=cell_axes)
    charge_norm = (mass * u * charge_direction).sum(axis=cell_axes)
    charge_gram = charge_norm.sum() if params.physics.adiabatic_electrons else charge_norm
    origin = {
        **field,
        "fm": fm,
        "mass": mass,
        "current": current,
        "velocity_first": first,
        "velocity_second": second,
        "edge": edge,
        "s": s,
        "surface": measure / measure.sum(),
        "charge": charge * quadrature * bn * theta,
        "u": u,
        "charge_direction": charge_direction,
        "charge_norm": charge_norm,
        "charge_inverse": 1 / charge_gram,
        "parallel_weight": parallel_weight,
        "velocity_weight": velocity_weight[..., 1:-1, :, :] * active[:-2] * active[2:],
        "ix": ix,
        "iy": iy,
        "present": True,
    }
    if params.physics.collisions:
        unit_fm = fm.reshape(-1, nv, len(mu), ns)[0]
        weight = unit_fm * intvp[:, None, None] * intmu[:, None] * bn
        origin["landau"] = landau_blocks(v, mu, bn, weight, theta, measure, params)
        origin["collision_mass_ratio"] = temperature
    if not params.physics.adiabatic_electrons:
        current_dual = u * current / np.where(active, mass, 1)
        origin["current_dual"] = current_dual

        origin["sigma"] = (u * current * current_dual).sum(axis=cell_axes)
        if not params.physics.nlapar:
            origin["integration"] = _integration_factors(s)
            if params.physics.collisions:
                # only the odd sector contributes to the electrostatic current multiplier
                dual = current_dual * origin["collision_mass_ratio"]
                half = (nv + 1) // 2
                odd = (dual - dual[:, ::-1])[:, :half] / 2
                blocks = origin["landau"][:, 1]
                row = np.empty((blocks.shape[1], ns))
                for i in range(ns):
                    cell = i if len(blocks) == ns else min(i, ns - 1 - i)
                    row[:, i] = np.einsum("ij,i->j", blocks[cell], odd[..., i].ravel())
                row = row.reshape(odd.shape)
                origin["landau_current"] = np.concatenate((row, -row[:, :nv // 2][:, ::-1]), axis=1)
    return jax.tree.map(jnp.asarray, OriginFactors(**origin))


def _orbit(z, origin):
    """Extend to each cell's velocity edges, apply the mixed flux, then fold back."""
    edge = origin.edge
    mu, cell = jnp.indices(edge.shape[1:])

    def species_flux(x, current, first, second):
        ext = jnp.take_along_axis(x, edge, axis=0)

        def ds(y):
            return jnp.einsum("ib,vmb->vmi", origin.s, y)

        def cv(y):
            return _velocity_flux(y, first, second)

        dz = ds(ext)
        flux = -0.5 * (current * dz + ds(current * ext - cv(ext)) + cv(dz))
        return jnp.zeros_like(x).at[edge, mu, cell].add(flux)

    apply = species_flux if z.ndim == 3 else jax.vmap(species_flux)
    return apply(z, origin.current, origin.velocity_first, origin.velocity_second)


def _potential(f, params, origin):
    rho = jnp.sum(origin.charge * f, axis=(0, 1))
    te = params.physics.tmp if params.physics.tmp_e is None else params.physics.tmp_e
    ne = params.physics.signz * params.physics.de if params.physics.de_e is None else params.physics.de_e
    return (te / ne) * (rho - jnp.sum(origin.surface * rho))


def _integration_factors(s):
    """Factor the periodic derivative with the first potential pinned to zero."""
    from scipy.sparse import csc_matrix, tril, triu
    from scipy.sparse.linalg import splu

    lu = splu(csc_matrix(s[1:, 1:]))

    def rows(matrix):
        row_counts = np.diff(matrix.indptr)
        width = max(row_counts)
        cols = np.zeros((len(row_counts), width), dtype=np.int32)
        values = np.zeros(cols.shape)
        for i, count in enumerate(row_counts):
            span = slice(matrix.indptr[i], matrix.indptr[i + 1])
            cols[i, :count] = matrix.indices[span]
            values[i, :count] = matrix.data[span]
        return cols, values

    return (np.argsort(lu.perm_r), rows(tril(lu.L, -1, format="csr")),
            rows(triu(lu.U, 1, format="csr")), lu.U.diagonal(), lu.perm_c)


def _integrate_field(field, origin):
    """Integrate S phi = field and fix the flux-surface average to zero."""
    order, lower, upper, diag, perm = origin.integration
    n = len(order)

    def forward(i, x):
        return x.at[i].add(-jnp.sum(lower[1][i] * x[lower[0][i]]))

    def backward(step, x):
        i = n - step - 1
        return x.at[i].set((x[i] - jnp.sum(upper[1][i] * x[upper[0][i]])) / diag[i])

    y = jax.lax.fori_loop(0, n, forward, field[1:][order])
    phi = jnp.pad(jax.lax.fori_loop(0, n, backward, y)[perm], (1, 0))
    return phi - jnp.sum(origin.surface * phi)


def _current_field(current, origin, params):
    sigma = origin.sigma
    if params.physics.nlapar:
        return current / sigma
    return (current - jnp.sum(current / sigma) / jnp.sum(1 / sigma)) / sigma


def _reported_plane(f, params, origin):
    if params.physics.adiabatic_electrons:
        return _potential(f, params, origin)
    x = f / origin.fm
    rhs = _orbit(x, origin) - _dissipation(x, origin)
    current = origin.current_dual * rhs
    if params.physics.collisions:
        current -= origin.landau_current * x
    field = _current_field(current.sum(axis=(0, 1, 2)), origin, params)
    return _integrate_field(field, origin)


def reported_origin_phi(phi, df, params, origin):
    ix, iy = origin.ix, origin.iy
    if params.physics.nlapar and not params.physics.adiabatic_electrons:
        value = jnp.zeros_like(phi[:, ix, iy])
    else:
        value = sharding.replicated(_reported_plane, df[..., ix, iy], params, origin)
    return phi.at[:, ix, iy].set(jnp.where(origin.present, value, phi[:, ix, iy]))


def _curvature(f):
    return jnp.roll(f, 1, axis=-1) - 2 * f + jnp.roll(f, -1, axis=-1)


def _cut_curvature(z, origin):
    """Project the curvature of h in the inverse field metric of each common row."""
    axes = tuple(range(z.ndim - 1))
    u = origin.u
    direction = u
    if origin.zeta is not None:
        z = z + origin.zeta * origin_bpar(z, origin)
        direction = u + origin.zeta * origin.row_shift
    mass = origin.parallel_weight
    rows = mass * _curvature(z)
    if origin.zeta is not None:
        pressure = (origin.zeta * rows).sum(axis=axes)
        rows += mass * origin.zeta * (origin.row_coupling * pressure)
    charge = (u * rows).sum(axis=axes)
    rows -= mass * direction * (charge / origin.row_charge_norm)
    return _curvature(origin.curvature_weight * rows)


def _dissipation(z, origin):
    """Apply the projected parallel curvature form and interior velocity curvature form."""
    mass, fm = origin.mass, origin.fm
    active = mass > 0
    axes = tuple(range(z.ndim - 1))
    u = origin.charge_direction
    dual = mass * origin.u / origin.charge_norm
    projected = jnp.where(active, z - u * (dual * z).sum(axis=axes), 0)

    raw = 0
    if origin.curvature_weight is None:
        rows = origin.parallel_weight * _curvature(fm * projected)
        raw = jnp.where(active, fm * _curvature(rows), 0)
    weighted = origin.velocity_weight * jnp.diff(projected, n=2, axis=-3)
    prefix = ((0, 0),) * (z.ndim - 3)
    pads = ((0, 0), (0, 0))
    raw = (
        raw
        + jnp.pad(weighted, (*prefix, (2, 0), *pads))
        - 2 * jnp.pad(weighted, (*prefix, (1, 1), *pads))
        + jnp.pad(weighted, (*prefix, (0, 2), *pads))
    )
    result = raw - dual * (u * raw).sum(axis=axes)
    if origin.zeta is not None:
        result += origin.pressure * origin.coupling * (origin.zeta * result).sum(axis=axes)
    if origin.curvature_weight is not None:
        result += _cut_curvature(z, origin)
    return result


def origin_bpar(x, origin):
    """Solve pressure balance at the origin for the normalized distribution f/F_M."""
    return -origin.kappa * (origin.pressure * x).sum(axis=(0, 1, 2))


def _plane_rate(f, params, origin, *, landau):
    fm, mass = origin.fm, origin.mass
    x = f / fm
    h = x
    if params.physics.adiabatic_electrons:
        h = h + origin.u * _potential(f, params, origin)
    elif params.physics.nlbpar:
        h = x + origin.zeta * origin_bpar(x, origin)
    rhs = _orbit(h, origin) - _dissipation(h if params.physics.adiabatic_electrons else x, origin)
    if params.physics.collisions:
        rhs -= origin.collision_mass_ratio * landau(h, origin.landau)
    if not params.physics.adiabatic_electrons:
        current_rate = jnp.sum(origin.current_dual * rhs, axis=(0, 1, 2))
        field = _current_field(current_rate, origin, params)
        rhs -= origin.u * origin.current * field
    return fm * rhs / jnp.where(mass > 0, mass, 1)


def origin_rate(df, params, origin, *, landau=apply_landau):
    """Return the field-coupled rate on the origin plane only."""
    ix, iy = origin.ix, origin.iy
    rate = sharding.replicated(partial(_plane_rate, landau=landau), df[..., ix, iy], params, origin)
    return jnp.where(origin.present & (origin.mass > 0), rate, 0)


def _projected_plane(f, params, origin):
    mass, fm = origin.mass, origin.fm
    x = jnp.where(mass > 0, f / fm, 0)
    axes = tuple(range(x.ndim - 1))
    u = origin.u
    residual = jnp.sum(mass * u * x, axis=None if params.physics.adiabatic_electrons else axes)
    shift = origin.charge_direction * (origin.charge_inverse * residual)
    if not params.physics.adiabatic_electrons:
        # velocity parity decouples charge and current, whose gram equals the field matrix
        current = jnp.sum(origin.current * u * x, axis=axes)
        shift += origin.current_dual * _current_field(current, origin, params)
    return jnp.where(mass > 0, fm * (x - shift), 0)


def project_origin(df, params, origin):
    """Project the origin onto its charge and current constraints in the energy metric."""
    ix, iy = origin.ix, origin.iy
    f = df[..., ix, iy]
    projected = sharding.replicated(_projected_plane, f, params, origin)
    return df.at[..., ix, iy].set(jnp.where(origin.present, projected, f))
