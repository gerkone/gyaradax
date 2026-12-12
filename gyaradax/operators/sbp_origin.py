"""Charge-conserving periodic SBP orbit for the Fourier origin."""

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.collisions import _D_thth, _D_vv, _collision_pairs
from gyaradax.operators.sbp_parallel import _block_stencil, _boundary_rows, _derivative, block_weights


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


def _plane(coeff, key, shape):
    """Broadcast a stage coefficient to the origin phase-space grid."""
    return np.broadcast_to(np.asarray(coeff[key]), shape + (1, 1))[..., 0, 0]


def _corner_coefficients(v, mu, bn, dv, mass, params, target_index):
    """Build masked corner gradients and equilibrium-weighted pair tensors.

    Args:
        v: Parallel speed centres.
        mu: Magnetic moment centres.
        bn: Magnetic field strength per parallel cell.
        dv: Parallel velocity spacing.
        mass: Cut-box Maxwellian mass in (vpar, mu, s) order.
        params: Species data and collision switches.
        target_index: Index of the scattered species.

    Returns:
        Signed inverse spacings masked at each face, and for each background
        its weighted tensor, equilibrium ratios across faces and optional moment basis.
    """
    vperp = np.sqrt(2 * mu)
    dvperp = 2 * vperp[0]
    centres = (np.arange(len(mu)) + 0.5) * dvperp
    if dvperp <= 0 or not np.allclose(vperp, centres, rtol=2e-13, atol=0):
        raise ValueError("sbp_origin collisions require uniform cell-centred vperp")
    dr = np.sqrt(bn) * dvperp
    r = vperp[:, None] * np.sqrt(bn)
    vp = v[:, None, None]
    energy = vp**2 + r**2
    speed = np.sqrt(energy)
    active = mass > 0
    gradients = []
    for axis, spacing in enumerate((dv, dr)):
        faces = []
        for sign in (-1, 1):
            valid = active & np.roll(active, -sign, axis)
            boundary = [slice(None)] * 3
            boundary[axis] = -1 if sign == 1 else 0
            valid[tuple(boundary)] = False
            faces.append(valid * (sign / spacing))
        gradients.append(tuple(faces))

    targets, backgrounds, coefficients = _collision_pairs(params)
    target = tuple(a[target_index] for a in targets)
    pairs = []
    for background in zip(*backgrounds):
        gamma, scale, _ = coefficients(target, background)
        pitch = np.asarray(_D_thth(speed, gamma, scale))
        radial = np.asarray(_D_vv(speed, gamma, scale)) if params.coll_en_scatter else 0
        ratio = float(target[2]) / float(background[2]) if params.coll_en_scatter else 1
        weight = mass * float(target[4]) / (4 * energy)
        pair = dict(
            vv=weight * (pitch * r**2 + radial * vp**2),
            vr=weight * (radial - pitch) * vp * r,
            rr=weight * (pitch * vp**2 + radial * r**2),
        )
        if ratio != 1:
            # combine the equilibrium weight with the gradient before exponentiating
            ratios = []
            for axis, faces in enumerate(gradients):
                neighbours = []
                for sign, face in zip((-1, 1), faces):
                    delta = energy - np.roll(energy, -sign, axis)
                    neighbours.append(np.exp(np.where(face != 0, (1 - ratio) * delta, 0)))
                ratios.append(tuple(neighbours))
            pair["ratios"] = tuple(ratios)
        self_pair = all(float(a) == float(b) for a, b in zip(target, background))
        # pitch-angle scattering alone conserves energy in every pair
        keep_energy = not params.coll_en_scatter or (self_pair and params.coll_ene_conservation)
        if keep_energy or (self_pair and params.coll_mom_conservation):
            moments = []
            if self_pair and params.coll_mom_conservation:
                moments.append(np.broadcast_to(vp, mass.shape))
            if keep_energy:
                offset = energy - energy[len(v) // 2, 0]
                mean = np.sum(mass * offset, axis=(0, 1)) / mass.sum(axis=(0, 1))
                moments.append(offset - mean)
            # orthonormalize in the cut-cell mass before applying the rank-two projector
            basis = []
            for moment in moments:
                for column in basis:
                    moment = moment - column * np.sum(mass * column * moment, axis=(0, 1))
                norm = np.sqrt((mass * moment**2).sum((0, 1)))
                basis.append(moment / np.where(norm > 0, norm, 1))
            pair["basis"] = tuple(basis)
        pairs.append(pair)
    return dict(gradients=tuple(gradients), pairs=tuple(pairs))


def _moment_project(x, mass, basis, transpose=False):
    """Apply the mass-orthogonal moment projector or its Euclidean transpose."""
    out = x
    for moment in basis:
        dual = mass * moment
        left, right = (dual, moment) if transpose else (moment, dual)
        out = out - left * jnp.sum(right * x, axis=(0, 1))
    return out


def _corner_pair(x, mass, gradients, pair):
    """Apply a pair stiffness as four corner gradients followed by their adjoints."""
    basis = pair.get("basis", ())
    y = _moment_project(x, mass, basis)
    v_ratio, r_ratio = pair.get("ratios", ((1, 1), (1, 1)))
    result = jnp.zeros_like(y)
    for sv, av, rv in zip((-1, 1), gradients[0], v_ratio):
        gv = av * (rv * jnp.roll(y, -sv, axis=0) - y)
        for sr, ar, rr in zip((-1, 1), gradients[1], r_ratio):
            gr = ar * (rr * jnp.roll(y, -sr, axis=1) - y)
            fv = av * (pair["vv"] * gv + pair["vr"] * gr)
            fr = ar * (pair["vr"] * gv + pair["rr"] * gr)
            result += jnp.roll(fv, sv, axis=0) - fv + jnp.roll(fr, sr, axis=1) - fr
    return _moment_project(result, mass, basis, transpose=True)


def precompute_sbp_origin(geometry, params, coeff):
    """Build the cut velocity box and periodic orbit on the concrete run grid.

    Args:
        geometry: Geometry and quadrature for one flux tube.
        params: SBP run parameters.
        coeff: Linear stage coefficients (``fmaxwl``, ``upar``, ``abs_dum2_par``,
            ``abs_dum2_vp``), so the origin shares the stage's Maxwellian, streaming
            speed and dissipation speeds.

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
    if not np.isfinite(params.disp_vp) or params.disp_vp < 0:
        raise ValueError("The SBP origin requires finite nonnegative disp_vp")
    norm = float(geometry["sgr_dist"]) * block_weights(params.parallel_closure, ns)
    rows, trace = _boundary_rows(params.parallel_closure)
    columns, weights = _block_stencil(rows, ns)
    link = np.zeros((1, 1), dtype=np.int32)
    periodic = dict(
        columns=columns, weights=weights, trace=trace, minus=link, plus=link, norm=norm[:, None, None]
    )
    derivative = _derivative(np.eye(ns)[:, :, None, None], periodic)[:, :, 0, 0].T
    theta = np.stack([_energy_box(v, m, bn, dv, intvp) for m in mu]).transpose(2, 0, 1)
    species_shape = () if params.adiabatic_electrons else (len(params.mas),)
    shape = (*species_shape, nv, len(mu), ns)
    density, temperature, charge = (
        np.asarray(value).reshape(*species_shape, 1, 1, 1)
        for value in (params.de, params.tmp, params.signz)
    )
    u = charge / temperature
    fm = _plane(coeff, "fmaxwl", shape)
    quadrature = density * intvp[:, None, None] * intmu[:, None]
    kinetic_mass = temperature * quadrature / (np.abs(ffun) * fm)
    mass = kinetic_mass * norm * fm**2 * theta
    # the stage stores the streaming coefficient with right-hand-side sign
    speed = -_plane(coeff, "upar", shape)
    current = mass * speed / norm
    active = theta > 0
    if not active.any(axis=0).all():
        raise ValueError("The SBP energy box contains an empty velocity interval")
    lo = active.argmax(axis=0)
    hi = nv - 1 - active[::-1].argmax(axis=0)
    edge = np.clip(np.arange(nv)[:, None, None], lo, hi)
    first, second = _velocity_bands(current, lo, hi)

    abs_par = _plane(coeff, "abs_dum2_par", shape)
    abs_vp = _plane(coeff, "abs_dum2_vp", shape)
    measure = norm / (bn * np.abs(ffun))
    ix, iy = xs[0], ys[0]
    velocity_weight = mass * params.disp_vp * abs_vp / (12 * dv)
    s = norm[:, None] * np.asarray(derivative)
    cell_axes = tuple(range(mass.ndim - 1))
    field = {}
    charge_direction = u
    if params.nlbpar:
        # The normalized gyroaverage 2 J1(x) / x tends to one.
        zeta = active * (2 * mu[:, None])
        pressure = mass * zeta
        # convert the cell mass to the local velocity quadrature in pressure balance
        coupling = float(params.beta) / (2 * measure)
        kappa = coupling / (1 + coupling * (pressure * zeta).sum(axis=cell_axes))
        field = dict(zeta=zeta, pressure=pressure, kappa=kappa, coupling=coupling)
        charge_direction = u + zeta * coupling * (pressure * u).sum(axis=cell_axes)
    charge_norm = (mass * u * charge_direction).sum(axis=cell_axes)
    charge_gram = charge_norm.sum() if params.adiabatic_electrons else charge_norm
    origin = {
        **field,
        "fm": fm,
        "theta": theta,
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
        "parallel_weight": params.disp_par / 12 * kinetic_mass * abs_par * active,
        "velocity_weight": velocity_weight[..., 1:-1, :, :] * active[:-2] * active[2:],
        "ix": ix,
        "iy": iy,
        "present": True,
    }
    if params.collisions:
        origin["corners"] = tuple(
            _corner_coefficients(v, mu, bn, dv, m, params, index)
            for index, m in enumerate(mass.reshape(-1, nv, len(mu), ns))
        )
    if not params.adiabatic_electrons:
        current_dual = u * current / np.where(active, mass, 1)
        origin["current_dual"] = current_dual

        origin["sigma"] = (u * current * current_dual).sum(axis=cell_axes)
        if not params.nlapar:
            origin["integration"] = _integration_factors(s)
    return jax.tree.map(jnp.asarray, origin)


def _orbit(z, origin):
    """Extend to each cell's velocity edges, apply the mixed flux, then fold back."""
    edge = origin["edge"]
    mu, cell = jnp.indices(edge.shape[1:])

    def species_flux(x, current, first, second):
        ext = jnp.take_along_axis(x, edge, axis=0)

        def ds(y):
            return jnp.einsum("ib,vmb->vmi", origin["s"], y)

        def cv(y):
            return _velocity_flux(y, first, second)

        dz = ds(ext)
        flux = -0.5 * (current * dz + ds(current * ext - cv(ext)) + cv(dz))
        return jnp.zeros_like(x).at[edge, mu, cell].add(flux)

    apply = species_flux if z.ndim == 3 else jax.vmap(species_flux)
    return apply(z, origin["current"], origin["velocity_first"], origin["velocity_second"])


def _potential(f, params, origin):
    rho = jnp.sum(origin["charge"] * f, axis=(0, 1))
    te = params.tmp if params.tmp_e is None else params.tmp_e
    ne = params.signz * params.de if params.de_e is None else params.de_e
    return (te / ne) * (rho - jnp.sum(origin["surface"] * rho))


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
    order, lower, upper, diag, perm = origin["integration"]
    n = len(order)

    def forward(i, x):
        return x.at[i].add(-jnp.sum(lower[1][i] * x[lower[0][i]]))

    def backward(step, x):
        i = n - step - 1
        return x.at[i].set((x[i] - jnp.sum(upper[1][i] * x[upper[0][i]])) / diag[i])

    y = jax.lax.fori_loop(0, n, forward, field[1:][order])
    phi = jnp.pad(jax.lax.fori_loop(0, n, backward, y)[perm], (1, 0))
    return phi - jnp.sum(origin["surface"] * phi)


def _current_field(current, origin, params):
    sigma = origin["sigma"]
    if params.nlapar:
        return current / sigma
    return (current - jnp.sum(current / sigma) / jnp.sum(1 / sigma)) / sigma


def reported_origin_phi(phi, df, params, origin):
    ix, iy = origin["ix"], origin["iy"]
    f = df[..., ix, iy]
    if params.adiabatic_electrons:
        value = _potential(f, params, origin)
    elif params.nlapar:
        value = jnp.zeros_like(phi[:, ix, iy])
    else:
        _, field = _origin_rhs(f, params, origin)
        value = _integrate_field(field, origin)
    return phi.at[:, ix, iy].set(jnp.where(origin["present"], value, phi[:, ix, iy]))


def _dissipation(z, origin):
    """Apply the projected parallel curvature form and interior velocity curvature form."""
    mass, fm = origin["mass"], origin["fm"]
    active = mass > 0
    axes = tuple(range(z.ndim - 1))
    u = origin["charge_direction"]
    dual = mass * origin["u"] / origin["charge_norm"]
    projected = jnp.where(active, z - u * (dual * z).sum(axis=axes), 0)

    def curvature(f):
        return jnp.roll(f, 1, axis=-1) - 2 * f + jnp.roll(f, -1, axis=-1)

    weighted_curvature = origin["parallel_weight"] * curvature(fm * projected)
    raw = jnp.where(active, fm * curvature(weighted_curvature), 0)
    weighted = origin["velocity_weight"] * jnp.diff(projected, n=2, axis=-3)
    prefix = ((0, 0),) * (z.ndim - 3)
    pads = ((0, 0), (0, 0))
    raw = (
        raw
        + jnp.pad(weighted, (*prefix, (2, 0), *pads))
        - 2 * jnp.pad(weighted, (*prefix, (1, 1), *pads))
        + jnp.pad(weighted, (*prefix, (0, 2), *pads))
    )
    result = raw - dual * (u * raw).sum(axis=axes)
    if "zeta" in origin:
        result += origin["pressure"] * origin["coupling"] * (origin["zeta"] * result).sum(axis=axes)
    return result


def origin_bpar(x, origin):
    """Solve pressure balance at the origin for the normalized distribution f/F_M."""
    return -origin["kappa"] * (origin["pressure"] * x).sum(axis=(0, 1, 2))


def _origin_rhs(f, params, origin):
    """Evaluate the weak rate and its parallel electric field on one plane."""
    fm, mass = origin["fm"], origin["mass"]
    x = f / fm
    h = x
    if params.adiabatic_electrons:
        h = h + origin["u"] * _potential(f, params, origin)
    elif params.nlbpar:
        h = x + origin["zeta"] * origin_bpar(x, origin)
    rhs = _orbit(h, origin) - _dissipation(h if params.adiabatic_electrons else x, origin)
    if params.collisions:
        blocks = []
        for i, corner in enumerate(origin["corners"]):
            x, m = (h, mass) if params.adiabatic_electrons else (h[i], mass[i])
            blocks.append(sum(_corner_pair(x, m, corner["gradients"], p) for p in corner["pairs"]))
        rhs -= blocks[0] if params.adiabatic_electrons else jnp.stack(blocks)
    field = None
    if not params.adiabatic_electrons:
        current_rate = jnp.sum(origin["current_dual"] * rhs, axis=(0, 1, 2))
        field = _current_field(current_rate, origin, params)
        rhs -= origin["u"] * origin["current"] * field
    return rhs, field


def origin_rate(df, params, origin):
    """Return the field-coupled rate on the origin plane only."""
    ix, iy = origin["ix"], origin["iy"]
    f = df[..., ix, iy]
    fm, mass = origin["fm"], origin["mass"]
    rhs, _ = _origin_rhs(f, params, origin)
    rate = fm * rhs / jnp.where(mass > 0, mass, 1)
    return jnp.where(origin["present"] & (mass > 0), rate, 0)


def project_origin(df, params, origin):
    """Project the origin onto its charge and current constraints in the energy metric."""
    ix, iy = origin["ix"], origin["iy"]
    mass, fm = origin["mass"], origin["fm"]
    f = df[..., ix, iy]
    x = jnp.where(mass > 0, f / fm, 0)
    axes = tuple(range(x.ndim - 1))
    u = origin["u"]
    residual = jnp.sum(mass * u * x, axis=None if params.adiabatic_electrons else axes)
    shift = origin["charge_direction"] * (origin["charge_inverse"] * residual)
    if not params.adiabatic_electrons:
        # velocity parity decouples charge and current, whose gram equals the field matrix
        current = jnp.sum(origin["current"] * u * x, axis=axes)
        shift += origin["current_dual"] * _current_field(current, origin, params)
    projected = jnp.where(mass > 0, fm * (x - shift), 0)
    return df.at[..., ix, iy].set(jnp.where(origin["present"], projected, f))
