"""Common-norm SBP-SAT parallel transport and field-coupled curvature damping.

The last three axes are always (s, kx, ky). Every Fourier plane shares the
same block norm. Only physical ends carry dense velocity-space penalties.
"""

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.poisson import ADIABATIC_SURFACE_FLOOR
from gyaradax.operators.stencils import VPAR_D1


def block_weights(scheme, ns):
    """Dimensionless diagonal norm of one cell-centred block."""
    if scheme == "sbp_4_1":
        end, minimum = np.array([25, 23]) / 24, 5
    elif scheme == "sbp_4_2":
        end, minimum = np.array([433, 285, 451, 367]) / 384, 8
    else:
        raise ValueError(f"Unknown SBP scheme {scheme!r}")
    if ns < minimum:
        raise ValueError(f"{scheme} requires ns >= {minimum} per block, got {ns}")
    return np.r_[end, np.ones(ns - 2 * len(end)), end[::-1]]


def _boundary_rows(scheme):
    """Left closure rows of Q = S + (t_R t_R^T - t_L t_L^T)/2."""
    if scheme == "sbp_4_1":
        trace = np.array([3, -1]) / 2
        upper = np.array([5 / 6])
    else:
        trace = np.array([15, -10, 3, 0]) / 8
        upper = np.array([985, -316, 51, 705, -200, 597]) / 768
    width = len(trace)
    skew = np.diag(np.full(width + 1, 2 / 3), 1) + np.diag(np.full(width, -1 / 12), 2)
    skew[np.triu_indices(width, 1)] = upper
    rows = (skew - skew.T)[:width]
    rows[:, :width] -= np.outer(trace, trace) / 2
    return rows, trace


def _linked(plane, links):
    """Gather the neighbouring plane across each face (unit transfer phase)."""
    return plane[..., jnp.maximum(links, 0), jnp.arange(links.shape[1])]


def _traces(x, trace):
    width = len(trace)
    left = jnp.einsum("s,...sxy->...xy", trace, x[..., :width, :, :])
    right = jnp.einsum("s,...sxy->...xy", trace[::-1], x[..., -width:, :, :])
    return left, right


def _lift(left, right, trace, x):
    width = len(trace)
    t = trace[:, None, None]
    return jnp.concatenate(
        (
            t * left[..., None, :, :],
            jnp.zeros_like(x[..., width:-width, :, :]),
            t[::-1] * right[..., None, :, :],
        ),
        axis=-3,
    )


def _derivative(x, sbp):
    """One block derivative plus the two halves of every central interface SAT."""
    rows, trace = sbp["boundary_rows"], sbp["trace"]
    width, support = rows.shape
    x = jnp.broadcast_to(x, x.shape[:-2] + sbp["plus"].shape)
    left = jnp.einsum("ij,...jxy->...ixy", rows, x[..., :support, :, :])
    right = jnp.einsum("ij,...jxy->...ixy", -rows[::-1, ::-1], x[..., -support:, :, :])
    mid = (x[..., :-4, :, :] - x[..., 4:, :, :]) / 12 + (
        x[..., 3:-1, :, :] - x[..., 1:-3, :, :]
    ) * (2 / 3)
    if width == 4:
        mid = mid[..., 2:-2, :, :]
    numerator = jnp.concatenate((left, mid, right), axis=-3)
    left_face, right_face = _traces(x, trace)
    minus, plus = sbp["minus"], sbp["plus"]
    jump_left = jnp.where(minus >= 0, left_face - _linked(right_face, minus), 0)
    jump_right = jnp.where(plus >= 0, _linked(left_face, plus) - right_face, 0)
    return (numerator + _lift(jump_left, jump_right, trace, x) / 2) / sbp["norm"]


def _curvature(f, sbp):
    """Undivided second difference, with no row at a missing neighbour."""
    minus, plus = sbp["minus"], sbp["plus"]
    first = jnp.where(
        minus >= 0, _linked(f[..., -1, :, :], minus) - 2 * f[..., 0, :, :] + f[..., 1, :, :], 0
    )
    last = jnp.where(
        plus >= 0, f[..., -2, :, :] - 2 * f[..., -1, :, :] + _linked(f[..., 0, :, :], plus), 0
    )
    middle = f[..., :-2, :, :] - 2 * f[..., 1:-1, :, :] + f[..., 2:, :, :]
    return jnp.concatenate((first[..., None, :, :], middle, last[..., None, :, :]), axis=-3)


def _metric_factors(columns, rows, skin, current):
    """Factor M^(1/2)(H-I)M^(-1/2) for one mode, arrays (s, velocity, rank)."""
    if skin is not None:
        # H = K (I + skin current^T). Include K acting on the skin column.
        skin = skin + columns @ (rows.swapaxes(1, 2) @ skin)
        columns = np.concatenate((columns, skin), axis=2)
        rows = np.concatenate((rows, current), axis=2)
    if not (np.isfinite(columns).all() and np.isfinite(rows).all()):
        raise ValueError("Cell field response must be finite")
    # Check only the joint row/column span. Its orthogonal complement is unchanged.
    r = np.linalg.qr(np.concatenate((columns, rows), axis=2), mode="r")
    left, right = np.split(r, 2, axis=2)
    update = left @ right.swapaxes(1, 2)
    skew = np.linalg.norm(update - update.swapaxes(1, 2), axis=(1, 2))
    if np.any(skew > 2e-13 * np.maximum(1, np.linalg.norm(update, axis=(1, 2)))):
        raise ValueError("Nonreciprocal cell field response in the kinetic energy metric")
    if np.any(np.linalg.eigvalsh(update) <= -1):
        raise ValueError("Cell field energy must be positive definite")
    return columns, rows


def _incoming(columns, rows, trace, normal, velocity):
    """Positive characteristic form in the scaled trace coordinates."""
    if normal == 1:
        columns, rows = columns[::-1], rows[::-1]
    energy = np.eye(len(velocity)) + np.einsum(
        "s,svi,swi->vw", trace, columns[: len(trace)], rows[: len(trace)]
    )
    if not np.allclose(energy, energy.T, rtol=1e-10, atol=2e-13):
        raise ValueError("Nonreciprocal extrapolated face energy")
    eig, basis = np.linalg.eigh(energy)
    if eig[0] <= 0:
        raise ValueError("Extrapolated face energy must be positive definite")
    root = (basis * np.sqrt(eig)) @ basis.T
    speed, modes = np.linalg.eigh((root * (normal * velocity)) @ root)
    characteristic = ((modes.T @ basis) / np.sqrt(eig)) @ basis.T
    return characteristic.T @ (np.maximum(speed, 0)[:, None] * characteristic)


def _field_data(pre, params, sbp):
    """Build the small Woodbury solves and validate H before assembling each true face."""
    mass, fz = sbp["mass"], sbp["maxwell"]
    shape = np.broadcast_shapes(mass.shape, pre["bessel"].shape)
    ns, nx, ny = shape[-3:]
    nv = int(np.prod(shape[:-3]))

    def cells(x):
        return np.moveaxis(np.broadcast_to(np.asarray(x), shape).reshape(nv, ns, nx, ny), 0, -1)

    m = cells(np.sqrt(mass))
    columns = [cells(fz * pre["bessel"])]
    if params.adiabatic_electrons:
        z, de, tmp = pre["phi_signz"], pre["phi_de"], pre["phi_tmp"]
        de_e, tmp_e = pre["phi_de_e"], pre["phi_tmp_e"]
        ell = (de_e / tmp_e + z**2 * de * (1 - pre["phi_gamma"]) / tmp).reshape(ns, nx, ny)
        inv_ell = np.asarray(1 / ell)
        surface_diag = np.asarray(tmp_e / de_e - jnp.sum(pre["phi_corr_weight"], axis=2)).reshape(
            nx, ny
        )
        average = np.asarray(pre["phi_ints"]).reshape(ns)
        sbp["average"] = average[:, None, None]
        sbp["zonal_lift"] = np.zeros((ns, nx, ny))
    else:
        ell = -pre["phi_diag"]
    rows = [cells(pre["phi_weight"] / ell)]
    if params.nlbpar:
        columns.append(cells(fz * pre["bpar_chi_factor"]))
        rows.append(cells(pre["bpar_weight"] / ell))

    velocity = cells(sbp["velocity"])[0, 0, 0]
    if params.nlapar:
        skin = cells(pre["g2f_factor"])
        current = cells((pre["apar_weight"] / pre["apar_diag"]).reshape(shape))

    # Allocate the output once. Only one mode's field factors and one dense
    # velocity-space eigensolve are live in addition to the compact face table.
    faces = np.argwhere(np.stack((sbp["minus"], sbp["plus"])) < 0).astype(np.int32)
    face_index = {tuple(face): i for i, face in enumerate(faces)}
    incoming = np.zeros((len(faces), nv, nv))
    field_rows = np.zeros((len(rows), nv, ns, nx, ny))
    geometry_ky = np.asarray(pre["ky_b"]).ravel()
    for ix, iy in np.ndindex(nx, ny):
        if not sbp["active"][ix, iy]:
            continue
        X = np.stack([col[:, ix, iy] for col in columns], axis=-1)
        Y = np.stack([row[:, ix, iy] for row in rows], axis=1)
        root = m[:, ix, iy, :, None]
        c, r = _metric_factors(
            root * X,
            Y.swapaxes(1, 2) / root,
            (skin[:, ix, iy, :, None] * root) if params.nlapar else None,
            (current[:, ix, iy, :, None] / root) if params.nlapar else None,
        )
        matrix = np.eye(len(rows)) + Y @ X
        field_rows[..., ix, iy] = np.moveaxis(np.linalg.solve(matrix, Y), 0, -1)
        if params.adiabatic_electrons and abs(geometry_ky[iy]) < 1e-10:
            # (ell + RX) phi - eta <phi> = R d. The local rows give
            # phi_0 = R d/(ell + RX). Restore the eliminated surface average.
            surface = surface_diag[ix, iy]
            if surface <= 0:
                raise ValueError("Active zonal polarization must be positive definite")
            # Invert the actual stage field map, including its small-diagonal
            # branch. With L = 1/ell, its field on f is L Rf + L <L Rf>/surface.
            if surface < ADIABATIC_SURFACE_FLOOR:
                surface = 1.0
            local = inv_ell[:, ix, iy]
            b = local / matrix[:, 0, 0]
            sbp["zonal_lift"][:, ix, iy] = b / (surface + average @ (local - b))
        for side, normal in enumerate((-1, 1)):
            index = face_index.get((side, ix, iy))
            if index is not None:
                incoming[index] = _incoming(c, r, sbp["trace"], normal, velocity)
    sbp.update(field_rows=field_rows, faces=faces, incoming=incoming)


def precompute_sbp_parallel(geometry, params, pre):
    """Concrete, one-time metric validation and face eigensolves before time stepping."""
    ns = len(geometry["ints"])
    ds = pre["sgr_dist"]
    norm = ds * block_weights(params.parallel_closure, ns)[:, None, None]
    rows, trace = _boundary_rows(params.parallel_closure)
    minus, plus = (np.asarray(geometry[key]) for key in ("ixminus", "ixplus"))
    ix, iy = np.indices(plus.shape)
    for link, reverse in ((plus, minus), (minus, plus)):
        valid = link >= 0
        if np.any(link[valid] >= len(link)) or np.any(reverse[link[valid], iy[valid]] != ix[valid]):
            raise ValueError("SBP requires reciprocal parallel links")
    active = (pre["kx_b"].reshape(-1, 1) != 0) | (np.abs(pre["ky_b"].reshape(-1)) >= 1e-10)
    vp = np.asarray(geometry["intvp"]).reshape(-1, 1, 1, 1, 1)
    mu = np.asarray(geometry["intmu"]).reshape(-1, 1, 1, 1)
    ffun = np.abs(geometry["ffun"]).reshape(ns, 1, 1)

    def species(x):
        return np.asarray(x).reshape((-1, 1, 1, 1, 1, 1) if not params.adiabatic_electrons else ())

    mass = species(params.de) * species(params.tmp) * vp * mu / (ffun * pre["fmaxwl"])
    fz = species(params.signz) * pre["fmaxwl"] / species(params.tmp)
    if not np.all(np.isfinite(mass) & (mass > 0)) or not np.isfinite(ds) or ds <= 0:
        raise ValueError("SBP requires positive finite kinetic quadrature and parallel spacing")
    speed = np.asarray(pre["upar"])
    scale = np.max(abs(speed), axis=tuple(range(speed.ndim - 3)), keepdims=True)
    if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError("SBP requires a positive streaming scale")
    velocity = speed[..., :1, :, :] / scale[..., :1, :, :]
    if not np.allclose(speed, scale * velocity, rtol=2e-13, atol=0):
        raise ValueError("SBP requires a separable streaming speed of fixed orientation")
    if not np.isfinite(params.disp_par) or params.disp_par < 0:
        raise ValueError("SBP curvature damping requires nonnegative disp_par")

    sbp = {
        "norm": norm,
        "boundary_rows": rows,
        "trace": trace,
        "minus": minus,
        "plus": plus,
        "active": np.asarray(active),
        "mass": mass,
        "maxwell": fz,
        "velocity": velocity,
        "amplitude": np.sqrt(mass * scale),
    }
    _field_data(pre, params, sbp)
    if plus.shape[1] > 1:
        # A fixed row width lets the CFL search map over ky under jit. Only
        # indices are padded, never the dense velocity-space penalty matrices.
        face_ky = sbp["faces"][:, 2]
        by_ky = [np.flatnonzero(face_ky == iy) for iy in range(plus.shape[1])]
        slots = np.full((len(by_ky), max(map(len, by_ky))), -1, dtype=np.int32)
        for iy, indices in enumerate(by_ky):
            slots[iy, : len(indices)] = indices
        sbp["ky_face_indices"] = slots
    sbp = jax.tree.map(jnp.asarray, sbp)
    sbp["field_gradient"] = -pre["upar"] * _derivative(fz, sbp)
    return sbp


def slice_sbp_ky(sbp, iky):
    """Restrict the precomputed operator and its physical face penalties to one ky."""
    block = dict(sbp)
    for key in ("minus", "plus", "active", "field_rows", "field_gradient", "zonal_lift"):
        if key in block:
            block[key] = jax.lax.dynamic_slice_in_dim(sbp[key], iky, 1, axis=-1)
    slots = block.pop("ky_face_indices")[iky]
    indices = jnp.maximum(slots, 0)
    faces = sbp["faces"][indices].at[:, 2].set(0)
    # Padded entries scatter beyond the kx grid and contribute no lift.
    block["faces"] = faces.at[:, 1].set(jnp.where(slots >= 0, faces[:, 1], sbp["plus"].shape[0]))
    block["incoming"] = sbp["incoming"][indices]
    return block


def _gyro_field(phi, bpar, pre):
    psi = pre["bessel"] * phi
    if bpar is not None:
        psi = psi + pre["bpar_chi_factor"] * bpar
    return psi


def _inverse(d, pre):
    """Return K^-1 d and its gyroaveraged even field, including the zonal surface solve."""
    sbp = pre["sbp"]
    fields = jnp.einsum("rvsxy,vsxy->rsxy", sbp["field_rows"], d.reshape((-1,) + d.shape[-3:]))
    phi = fields[0]
    if "zonal_lift" in sbp:
        phi = phi + sbp["zonal_lift"] * jnp.sum(sbp["average"] * phi, axis=0)
    psi = _gyro_field(phi, fields[1] if len(fields) == 2 else None, pre)
    return d - sbp["maxwell"] * psi, psi


def _velocity_derivative(f, dv):
    """Fourth-order centred D_v, with zero exterior samples."""
    v = jnp.moveaxis(f, -5, 0)
    ext = jnp.pad(v, [(2, 2)] + [(0, 0)] * (f.ndim - 1))
    diff = sum(c * ext[i : i + len(v)] for i, c in enumerate(VPAR_D1) if c)
    return jnp.moveaxis(diff, 0, -5) / dv


def _face_lift(x, sbp):
    # Gather only true open faces into (face, velocity), then scatter their lifts.
    traces = jnp.stack(_traces(x, sbp["trace"]))
    planes = jnp.moveaxis(traces, (-2, -1), (1, 2))
    side, ix, iy = sbp["faces"].T
    values = planes[side, ix, iy].reshape(len(side), sbp["incoming"].shape[1])
    penalties = jnp.einsum("bij,bj->bi", sbp["incoming"], values)
    lifts = (
        jnp.zeros_like(planes).at[side, ix, iy].set(penalties.reshape((len(side),) + x.shape[:-3]))
    )
    left, right = jnp.moveaxis(lifts, (1, 2), (-2, -1))
    return _lift(left, right, sbp["trace"], x) / sbp["norm"]


def sbp_parallel_rhs(df, phi, apar, bpar, params, pre):
    """Orbit and damping contributions to dg/dt, evaluated on physical stage f.

    Ampère has already acted in g_to_f. Only the even fields enter h = K f.
    """
    sbp = pre["sbp"]
    mass, amplitude = sbp["mass"], sbp["amplitude"]
    metric = mass * sbp["norm"]
    h = df + sbp["maxwell"] * _gyro_field(phi, bpar, pre)
    x = amplitude * h
    orbit = amplitude / mass * (sbp["velocity"] * _derivative(x, sbp) - _face_lift(x, sbp))

    def remainder(h):
        f, psi = _inverse(h, pre)
        return sbp["field_gradient"] * psi + pre["utrap"] * _velocity_derivative(f, pre["dvp"])

    adjoint = jax.linear_transpose(remainder, h)(jnp.conj(metric * h))[0].conj() / metric
    result = orbit + (remainder(h) - adjoint) / 2
    if isinstance(params.disp_par, (int, float)) and params.disp_par == 0:
        return result

    # ds Xi = ds M kappa with kappa = disp_par |U|_diss / (12 ds).
    def delta(f):
        return _curvature(f, sbp)

    weighted = (params.disp_par / 12) * mass * pre["abs_dum2_par"] * delta(df)
    raw = -jax.linear_transpose(delta, df)(weighted)[0] / metric
    damping, _ = _inverse(raw, pre)
    return result + damping
