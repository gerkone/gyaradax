"""Common-norm SBP-SAT parallel transport and field-coupled curvature damping.

The last three axes are always (s, kx, ky). Every Fourier plane shares the
same block norm. Only physical ends carry dense velocity-space penalties.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import i0e

from gyaradax.operators.ampere import apar_response, maxwellian, precompute_bpar
from gyaradax.operators.poisson import (
    ADIABATIC_SURFACE_FLOOR,
    _adiabatic_charge_weight,
    _kinetic_phi_weights,
    _species_bessel_and_b,
)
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
    return columns, rows


def _validate_cells(columns, rows):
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


def _incoming(energy, normal, velocity):
    """Positive characteristic form in the scaled trace coordinates."""
    if not np.allclose(energy, energy.T, rtol=1e-10, atol=2e-13):
        raise ValueError("Nonreciprocal face energy")
    eig, basis = np.linalg.eigh(energy)
    if eig[0] <= 0:
        raise ValueError("Face energy must be positive definite")
    root = (basis * np.sqrt(eig)) @ basis.T
    speed, modes = np.linalg.eigh((root * (normal * velocity)) @ root)
    characteristic = ((modes.T @ basis) / np.sqrt(eig)) @ basis.T
    return characteristic.T @ (np.maximum(speed, 0)[:, None] * characteristic)


def _kinetic_metric(geometry, params, fmax):
    def species(x):
        return np.asarray(x).reshape(() if params.adiabatic_electrons else (-1, 1, 1, 1, 1, 1))

    vp = np.asarray(geometry["intvp"]).reshape(-1, 1, 1, 1, 1)
    mu = np.asarray(geometry["intmu"]).reshape(-1, 1, 1, 1)
    ffun = np.abs(geometry["ffun"]).reshape(-1, 1, 1)
    mass = species(params.de) * species(params.tmp) * vp * mu / (ffun * fmax)
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("SBP requires positive finite kinetic quadrature")
    return mass, species(params.signz) * fmax / species(params.tmp)


def _field_diagonal(pre, params):
    if params.adiabatic_electrons:
        return (
            pre["phi_de_e"] / pre["phi_tmp_e"]
            + pre["phi_signz"] ** 2 * pre["phi_de"] * (1 - pre["phi_gamma"]) / pre["phi_tmp"]
        )
    return -pre["phi_diag"]


def _mode_response(pre, params, mass, fz):
    """Prepare local field maps on arbitrary s samples, accessed one Fourier mode at a time."""
    shape = np.broadcast_shapes(mass.shape, pre["bessel"].shape)
    ns, nx, ny = shape[-3:]
    nv = int(np.prod(shape[:-3]))

    def cells(x):
        return np.moveaxis(np.broadcast_to(np.asarray(x), shape).reshape(nv, ns, nx, ny), 0, -1)

    m = cells(np.sqrt(mass))
    columns = [cells(fz * pre["bessel"])]
    ell = _field_diagonal(pre, params)
    rows = [cells(pre["phi_weight"] / ell)]
    if params.nlbpar:
        columns.append(cells(fz * pre["bpar_chi_factor"]))
        rows.append(cells(pre["bpar_weight"] / ell))

    if params.nlapar:
        skin = cells(pre["g2f_factor"])
        current = cells((pre["apar_weight"] / pre["apar_diag"]).reshape(shape))

    def mode(ix, iy):
        X = np.stack([col[:, ix, iy] for col in columns], axis=-1)
        Y = np.stack([row[:, ix, iy] for row in rows], axis=1)
        root = m[:, ix, iy, :, None]
        columns_scaled, rows_scaled = _metric_factors(
            root * X,
            Y.swapaxes(1, 2) / root,
            (skin[:, ix, iy, :, None] * root) if params.nlapar else None,
            (current[:, ix, iy, :, None] / root) if params.nlapar else None,
        )
        return X, Y, columns_scaled, rows_scaled

    return mode


def _sampled_face_geometry(geometry, trace):
    """Reconstruct geometry on both faces of a cell-centred SBP block."""
    # Read each stencil from the boundary inwards, omitting zero trace weights.
    offsets = np.flatnonzero(trace)
    indices = np.stack((offsets, -1 - offsets))
    weights = trace[offsets]
    bn = np.asarray(geometry["bn"], dtype=np.float64)[indices]
    ffun = np.asarray(geometry["ffun"], dtype=np.float64)[indices]
    gyy, gyx, gxx = np.moveaxis(np.asarray(geometry["little_g"], dtype=np.float64)[indices], -1, 0)

    def positive_face(values, name):
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"SBP face reconstruction requires finite positive {name} samples")
        with np.errstate(over="ignore"):
            result = np.exp(np.log(values) @ weights)
        if not np.all(np.isfinite(result) & (result > 0)):
            raise ValueError(f"Reconstructed {name} is outside the floating-point range")
        return result

    # k_perp^2 = residual * ky^2 + gxx * (kx + shear * ky)^2.
    # Extrapolating the two positive factors in log coordinates preserves
    # definiteness even when the off-diagonal shear changes rapidly.
    radial = positive_face(gxx, "radial metric")
    shear = gyx / gxx
    residual = positive_face(gyy - gyx * shear, "perpendicular Schur complement")
    shear_face = shear @ weights
    cross = radial * shear_face
    binormal = residual + cross * shear_face
    if not np.all(np.isfinite(binormal) & (binormal - cross * (cross / radial) > 0)):
        raise ValueError("Reconstructed perpendicular metric lost positive definiteness")
    return {
        "bn": jnp.asarray(positive_face(bn, "magnetic field")),
        "ffun": jnp.asarray(np.sign(ffun[:, 0]) * positive_face(np.abs(ffun), "|F|")),
        "little_g": jnp.asarray(np.stack((binormal, cross, radial), axis=-1)),
    }


def _endpoint_response(geometry, params, cell_pre, trace):
    """Build the local g -> h field map at the physical endpoints."""
    if "face_bn" in geometry:
        samples = {k: geometry["face_" + k] for k in ("bn", "ffun", "little_g")}
    else:
        samples = _sampled_face_geometry(geometry, trace)
    face = {**geometry, **samples}
    for key in ("de", "mas", "signz", "tmp", "vthrat"):
        face[key] = jnp.atleast_1d(getattr(params, key))
    bessel, b = _species_bessel_and_b(face)
    vp = face["vpgr"].reshape(-1, 1, 1, 1, 1)
    mu = face["mugr"].reshape(-1, 1, 1, 1)
    bn = face["bn"].reshape(-1, 1, 1)
    de = face["de"].reshape(-1, 1, 1, 1, 1, 1)
    fmax = maxwellian(de, params.dgrid, vp**2, bn, mu)
    if params.adiabatic_electrons:
        bessel, fmax = bessel[0], fmax[0]
        scalars = ("phi_tmp", "phi_de", "phi_tmp_e", "phi_de_e", "phi_signz")
        pre = {key: cell_pre[key] for key in scalars}
        pre["phi_gamma"] = i0e(b[0])
        pre["phi_weight"] = _adiabatic_charge_weight(
            params.signz,
            params.de,
            face["intmu"].reshape(-1, 1, 1, 1),
            face["intvp"].reshape(-1, 1, 1, 1, 1),
            bessel,
            bn,
        )
    elif params.nlbpar:
        pre = precompute_bpar(face, params, {"bessel": bessel})
    else:
        weight, diag = _kinetic_phi_weights(face, bessel, b)
        pre = {"phi_weight": weight, "phi_diag": diag}
    pre["bessel"] = bessel
    if params.nlapar:
        pre.update(apar_response(face, params, bessel, fmax))
    return _mode_response(pre, params, *_kinetic_metric(face, params, fmax))


def _field_data(geometry, pre, params, sbp):
    """Build volume Woodbury solves and characteristic penalties at true open ends."""
    mass, fz = sbp["mass"], sbp["maxwell"]
    shape = np.broadcast_shapes(mass.shape, pre["bessel"].shape)
    ns, nx, ny = shape[-3:]
    nv = int(np.prod(shape[:-3]))
    velocity = np.broadcast_to(np.asarray(sbp["velocity"]), shape)[..., 0, 0, 0].reshape(nv)
    cells = _mode_response(pre, params, mass, fz)
    if params.adiabatic_electrons:
        inv_ell = np.asarray(1 / _field_diagonal(pre, params)).reshape(ns, nx, ny)
        surface_diag = np.asarray(
            pre["phi_tmp_e"] / pre["phi_de_e"] - jnp.sum(pre["phi_corr_weight"], axis=2)
        ).reshape(nx, ny)
        average = np.asarray(pre["phi_ints"]).reshape(ns)
        sbp["average"] = average[:, None, None]
        sbp["zonal_lift"] = np.zeros((ns, nx, ny))

    field_rows = np.zeros((1 + int(params.nlbpar), nv, ns, nx, ny))
    geometry_ky = np.asarray(pre["ky_b"]).ravel()
    for ix, iy in np.ndindex(nx, ny):
        if not sbp["active"][ix, iy]:
            continue
        X, Y, c, r = cells(ix, iy)
        _validate_cells(c, r)
        matrix = np.eye(Y.shape[1]) + Y @ X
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
    faces = np.argwhere(np.stack((sbp["minus"], sbp["plus"])) < 0).astype(np.int32)
    incoming = np.zeros((len(faces), nv, nv))
    if len(faces):
        endpoints = _endpoint_response(geometry, params, pre, sbp["trace"])
        identity = np.eye(nv)
        for index, (side, ix, iy) in enumerate(faces):
            if not sbp["active"][ix, iy]:
                continue
            _, _, fc, fr = endpoints(ix, iy)
            energy = identity + fc[side] @ fr[side].T
            incoming[index] = _incoming(energy, 2 * side - 1, velocity)
    face_slot = np.full((2, nx, ny), -1, dtype=np.int32)
    face_slot[tuple(faces.T)] = np.arange(len(faces))
    sbp.update(field_rows=field_rows, faces=faces, face_slot=face_slot, incoming=incoming)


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
    mass, fz = _kinetic_metric(geometry, params, pre["fmaxwl"])
    if not np.isfinite(ds) or ds <= 0:
        raise ValueError("SBP requires positive finite parallel spacing")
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
    _field_data(geometry, pre, params, sbp)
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
    block["faces"] = sbp["faces"][indices].at[:, 2].set(0)
    block["incoming"] = sbp["incoming"][indices]
    # Padded entries are never picked by the local slot map.
    face_slot = jax.lax.dynamic_slice_in_dim(sbp["face_slot"], iky, 1, axis=-1)
    match = (face_slot[..., None] == slots) & (slots >= 0)
    block["face_slot"] = jnp.where(jnp.any(match, -1), jnp.argmax(match, -1), -1).astype(jnp.int32)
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
    # Gather only true open faces into (face, velocity), then gather their lifts back per plane.
    if sbp["faces"].shape[0] == 0:
        return jnp.zeros_like(x)
    traces = jnp.stack(_traces(x, sbp["trace"]))
    planes = jnp.moveaxis(traces, (-2, -1), (1, 2))
    side, ix, iy = sbp["faces"].T
    values = planes[side, ix, iy].reshape(len(side), sbp["incoming"].shape[1])
    penalties = jnp.einsum("bij,bj->bi", sbp["incoming"], values)
    penalties = penalties.reshape((len(side),) + x.shape[:-3])
    slot = sbp["face_slot"]
    picked = jnp.moveaxis(penalties[jnp.maximum(slot, 0)], (1, 2), (-2, -1))
    open_face = (slot >= 0).reshape((2,) + (1,) * (x.ndim - 3) + slot.shape[1:])
    left, right = jnp.where(open_face, picked, 0)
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
