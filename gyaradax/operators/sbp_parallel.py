"""Common-norm SBP-SAT parallel transport and field-coupled volume damping.

The last three axes are always (s, kx, ky). Every Fourier plane shares the
same block norm. Only physical ends carry field-coupled characteristic penalties.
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
    even_moment,
    parallel_moment,
    velocity_pairs,
)
from gyaradax.operators.stencils import VPAR_D1, VPAR_D4

# compact moments of the skin factor K, in the order returned by sbp_moments.
SKIN_KEYS = ("skin_q", "skin_t", "skin_speed_q")


def block_weights(scheme, ns):
    """Dimensionless diagonal norm of one cell-centred block."""
    if scheme == "sbp_4_1":
        end, minimum = np.array([25, 23]) / 24, 5
    elif scheme in ("sbp_4_2", "sbp_4_2_linked"):
        end, minimum = np.array([433, 285, 451, 367]) / 384, 8
    else:
        raise ValueError(f"Unknown SBP scheme {scheme!r}")
    if ns < minimum:
        raise ValueError(f"{scheme} requires ns >= {minimum} per block, got {ns}")
    return np.r_[end, np.ones(ns - 2 * len(end)), end[::-1]]


def _centred_upper(n):
    """Strict upper triangle of the centred fourth-order stencil."""
    return np.diag(np.full(n - 1, VPAR_D1[3]), 1) + np.diag(np.full(n - 2, VPAR_D1[4]), 2)


def _boundary_rows(scheme):
    """Left closure rows of Q = S + (t_R t_R^T - t_L t_L^T)/2."""
    if scheme == "sbp_4_1":
        trace = np.array([3, -1]) / 2
        upper = np.array([5 / 6])
    else:
        trace = np.array([15, -10, 3, 0]) / 8
        upper = np.array([985, -316, 51, 705, -200, 597]) / 768
    width = len(trace)
    skew = _centred_upper(width + 2)
    skew[np.triu_indices(width, 1)] = upper
    rows = (skew - skew.T)[:width]
    rows[:, :width] -= np.outer(trace, trace) / 2
    return rows, np.trim_zeros(trace, "b")


def _link_matrix(rows):
    """Return the change in Q on the eight cells around one connected face.

    Start with centred FD4. In norm coordinates, exactness through degree two
    fixes the first three columns of the skew correction in a polynomial QR
    basis. Fit the free part of the cubic column and set the remaining free
    entries to zero for minimum Frobenius distance from FD4.
    """
    x = np.arange(8) - 3.5
    w = np.roll(block_weights("sbp_4_2_linked", 8), 4)
    root = np.sqrt(w)
    powers = np.vander(x, 4, increasing=True)
    slopes = np.column_stack((np.zeros(8), np.ones(8), 2 * x, 3 * x**2))
    basis, r = np.linalg.qr(root[:, None] * powers, mode="complete")
    target = ((w - 1) / root)[:, None] * slopes
    columns = np.linalg.solve(r[:4].T, (basis.T @ target).T).T
    lower = np.zeros((8, 8))
    lower[:, :4] = np.tril(columns, -1)
    scaled = root[:, None] * basis
    delta = scaled @ (lower - lower.T) @ scaled.T
    # enforce reflection and skew symmetry to roundoff before sharing the two orientations
    delta = (delta - delta[::-1, ::-1]) / 2
    delta = (delta - delta.T) / 2
    # The last two columns on either side already agree with the block
    # stencil. Only the four cells touching each side need a correction.
    centred = _centred_upper(8)
    change = centred - centred.T + delta
    change[4:, 4:] -= rows[:, :4]
    change[:4, :4] += rows[::-1, 3::-1]
    return change


def _link_indices(minus):
    """Enumerate each reciprocal link once, indexed by its receiving left face."""
    minus = np.asarray(minus)
    ix, iy = np.nonzero(minus >= 0)
    previous = minus[ix, iy]
    slots = np.full((2,) + minus.shape, -1, dtype=np.int32)
    slots[0, ix, iy] = slots[1, previous, iy] = np.arange(len(ix))
    return {"link_pairs": np.array([ix, previous, iy], dtype=np.int32), "link_slot": slots}


def _parallel_stencil(scheme, norm, minus, plus):
    """Assemble the derivative used by streaming, the orbit adjoint and the origin."""
    rows, trace = _boundary_rows(scheme)
    stencil = {"norm": norm[:, None, None], "minus": minus, "plus": plus, "trace": trace}
    columns, weights = _block_stencil(rows, len(norm))
    stencil.update(columns=columns, weights=weights)
    if scheme == "sbp_4_2_linked":
        stencil.update(link_matrix=_link_matrix(rows), **_link_indices(minus))
    return stencil


def _linked(plane, links):
    """Gather the neighbouring plane across each face (unit transfer phase)."""
    return plane[..., jnp.maximum(links, 0), jnp.arange(links.shape[1])]


def _block_stencil(rows, ns):
    """Pack the nonzero columns of Q, including the wider closure rows."""
    width, support = rows.shape
    interior = VPAR_D1
    count = max(np.count_nonzero(interior), np.count_nonzero(rows, axis=1).max())
    columns = np.zeros((count, ns), dtype=np.int32)
    weights = np.zeros((count, ns))
    for i in range(ns):
        if i < width:
            start, row = 0, rows[i]
        elif i >= ns - width:
            start, row = ns - support, -rows[ns - 1 - i, ::-1]
        else:
            start, row = i - 2, interior
        idx = np.flatnonzero(row)
        columns[: len(idx), i] = start + idx
        weights[: len(idx), i] = row[idx]
    return columns, weights[..., None, None]


def _traces(sample, trace):
    left = sum(c * sample(i) for i, c in enumerate(trace))
    right = sum(c * sample(-1 - i) for i, c in enumerate(trace))
    return left, right


def _lift(left, right, trace, ns):
    width = len(trace)
    t = trace[:, None, None]
    middle = left.shape[:-2] + (ns - 2 * width,) + left.shape[-2:]
    return jnp.concatenate(
        (
            t * left[..., None, :, :],
            jnp.zeros(middle, left.dtype),
            t[::-1] * right[..., None, :, :],
        ),
        axis=-3,
    )


def _face_jumps(traces, sbp, *, streaming):
    """Return one jump per side, before lifting to the receiving rows."""
    left, right = traces
    minus, plus = sbp["minus"], sbp["plus"]
    left, right = (jnp.broadcast_to(z, z.shape[:-2] + plus.shape) for z in (left, right))
    jump_left = jnp.where(minus >= 0, left - _linked(right, minus), 0) / 2
    jump_right = jnp.where(plus >= 0, _linked(left, plus) - right, 0) / 2
    if streaming:
        velocity = sbp["velocity"][..., 0, :, :]
        penalty_left, penalty_right = _face_penalties(left, right, sbp)
        jump_left = velocity * jump_left - penalty_left
        jump_right = velocity * jump_right - penalty_right
    return jump_left, jump_right


def _link_correction(x, sbp):
    """Replace the two open closures at each connected face in Q coordinates."""
    ix, previous, iy = sbp["link_pairs"]
    if ix.size == 0:
        return jnp.zeros(sbp["plus"].shape, dtype=x.dtype)
    x = jnp.broadcast_to(x, x.shape[:-2] + sbp["plus"].shape)
    matrix = sbp["link_matrix"]
    width = matrix.shape[0] // 2
    window = jnp.concatenate((x[..., -width:, previous, iy], x[..., :width, ix, iy]), axis=-2)

    def contract(v):
        return sum(matrix[:, i, None] * v[..., i : i + 1, :] for i in range(len(matrix)))

    if jnp.iscomplexobj(x):
        change = jax.lax.complex(contract(window.real), contract(window.imag))
    else:
        change = contract(window)
    # Keep only the compact interface data separate. XLA can then fuse the
    # local block taps and the gather below into the final spatial update.
    change = jax.lax.optimization_barrier(change)
    left, right = sbp["link_slot"]

    def pick(values, slots):
        return jnp.where(slots >= 0, values[..., jnp.maximum(slots, 0)], 0)

    middle = jnp.zeros_like(x[..., width:-width, :, :])
    return jnp.concatenate(
        (pick(change[..., width:, :], left), middle, pick(change[..., :width, :], right)),
        axis=-3,
    )


def _derivative_numerator(x, sbp):
    """Apply Q including reciprocal links, before dividing by the block norm."""

    def sample(i):
        return x[..., i, :, :]

    taps = zip(sbp["columns"], sbp["weights"])
    numerator = sum(c * sample(i) for i, c in taps)
    if "link_matrix" in sbp:
        return numerator + _link_correction(x, sbp)
    jumps = _face_jumps(_traces(sample, sbp["trace"]), sbp, streaming=False)
    return numerator + _lift(*jumps, sbp["trace"], len(sbp["norm"]))


def _derivative(x, sbp):
    """Apply the SBP derivative including reciprocal links."""
    return _derivative_numerator(x, sbp) / sbp["norm"]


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


def _characteristic_form(energy, velocity, *, absolute=False):
    """Split reduced face or volume characteristics in scaled trace coordinates."""
    if not np.allclose(energy, energy.mT, rtol=1e-10, atol=2e-13):
        raise ValueError("Nonreciprocal characteristic energy")
    eig, basis = np.linalg.eigh(energy)
    rounding = np.finfo(np.float64).eps * np.max(abs(eig), axis=-1, keepdims=True)
    if np.any(eig[:, :1] < -rounding) or np.any(rounding == 0):
        raise ValueError("Characteristic energy must be positive definite")
    root_eig = np.sqrt(np.where(eig > 0, eig, rounding))
    root = (basis * root_eig[:, None, :]) @ basis.mT
    speed, modes = np.linalg.eigh((root * velocity[:, None, :]) @ root)
    characteristic = ((modes.mT @ basis) / root_eig[:, None, :]) @ basis.mT
    weights = np.abs(speed) if absolute else np.maximum(speed, 0)
    return characteristic.mT @ (weights[:, :, None] * characteristic)


def _reflection(nsp, nvp, rank):
    """Positive nodes, their mirrored partners and centre nodes in (species, v, rank) order."""
    m = nvp // 2
    ids = np.arange(nsp * nvp * rank).reshape(nsp, nvp, rank)
    return ids[:, nvp - m :].ravel(), ids[:, :m][:, ::-1].ravel(), ids[:, m : nvp - m].ravel()


def _even_odd_incoming(energy, speed, hi, lo, centre):
    """Incoming corrections C_e, C_o of reflection-symmetric face energies.

    With reflection J, J E J = E and J V J = -V. In the normalized even/odd
    basis E is block diagonal and V couples the blocks through D = diag(speed).
    For E_e = R_e^2, E_o = R_o^2 and R_e D R_o = U S W^T, the correction
    P - V_+ = (E^(-1/2) |E^(1/2) V E^(1/2)| E^(-1/2) - |V|)/2 has blocks
    C_e = (R_e^-1 U S U^T R_e^-1 - |D|)/2 and C_o = (R_o^-1 W S W^T R_o^-1 - |D|)/2.
    Zero-speed centre nodes give zero rows and columns of P, so the blocks
    use the principal submatrix without them. Positivity and the rounding
    floor of the eigenvalues follow the full energy, as in the general split.

    Args:
        energy: Reduced face energies, (batch, n, n).
        speed: Signed speed at the upper node of each pair, (m,).
        hi: Positive node of each pair.
        lo: Mirrored negative node of each pair.
        centre: Zero-speed nodes.

    Returns:
        Corrections stacked as (batch, 2, m, m), even block first.
    """
    if not np.allclose(energy, energy.mT, rtol=1e-10, atol=2e-13):
        raise ValueError("Nonreciprocal face energy")

    def block(rows, cols):
        return energy[:, rows[:, None], cols]

    reflected = (
        np.allclose(block(hi, hi), block(lo, lo), rtol=1e-10, atol=2e-13)
        and np.allclose(block(hi, lo), block(lo, hi), rtol=1e-10, atol=2e-13)
        and np.allclose(block(centre, hi), block(centre, lo), rtol=1e-10, atol=2e-13)
    )
    if not reflected:
        raise ValueError("Face energy must be reflection symmetric on a paired velocity grid")
    same = (block(hi, hi) + block(lo, lo)) / 2
    cross = (block(hi, lo) + block(lo, hi)) / 2
    blocks = np.stack((same + cross, same - cross), axis=1)
    border = (block(hi, centre) + block(lo, centre)) / np.sqrt(2)
    even = np.block([[blocks[:, 0], border], [border.mT, block(centre, centre)]])
    bounds = [np.linalg.eigvalsh(x) for x in (even, blocks[:, 1])]
    scale = np.max([np.max(abs(x), axis=-1, initial=0) for x in bounds], axis=0)
    rounding = np.finfo(np.float64).eps * scale[:, None]
    if any(np.any(x[:, :1] < -rounding) for x in bounds) or np.any(rounding == 0):
        raise ValueError("Face energy must be positive definite")
    eig, basis = np.linalg.eigh(blocks)
    root_eig = np.sqrt(np.where(eig > 0, eig, rounding[:, None]))
    root = (basis * root_eig[..., None, :]) @ basis.mT
    inverse = (basis / root_eig[..., None, :]) @ basis.mT
    u, singular, wt = np.linalg.svd((root[:, 0] * speed) @ root[:, 1])
    absolute = np.stack(((u * singular[:, None]) @ u.mT, (wt.mT * singular[:, None]) @ wt), 1)
    core = inverse @ absolute @ inverse
    idx = np.arange(len(speed))
    core[..., idx, idx] -= abs(speed)
    return core / 2


def _face_factors(faces, endpoints, velocity, nmu, paired):
    """Compute the coupled mu span and incoming correction at each face.

    Both factors of the metric update lie in the lifted mu span. On its
    orthogonal complement the metric is identity, and velocity preserves
    both spaces since it is constant over mu. The incoming split therefore
    reduces exactly to a core split plus diagonal upwinding on the complement.
    For each species, scale each nonzero coupling vector to unit maximum
    amplitude before finding this span. The SVD rank tolerance is the largest
    singular value times the larger matrix dimension times FP64 epsilon.

    Args:
        faces: Active open (side, kx, ky) indices.
        endpoints: Local field response for a Fourier mode.
        velocity: Signed streaming velocity by species and parallel velocity.
        nmu: Number of magnetic moment nodes.
        paired: Whether the velocity grid and quadrature are reflection symmetric.

    Returns:
        Orthonormal mu bases and reduced corrections to diagonal upwinding,
        as even and odd blocks over mirrored velocity pairs when ``paired``.
    """
    nsp, nvp = velocity.shape
    bases = []
    factors = []
    rank = 0
    for side, ix, iy in faces:
        _, _, columns, rows = endpoints(ix, iy)
        joint = np.concatenate((columns[side], rows[side]), axis=-1)
        joint = joint.reshape(nsp, nvp, nmu, -1)
        scale = np.max(abs(joint), axis=(1, 2), keepdims=True)
        profiles = joint / np.where(scale > 0, scale, 1)
        samples = profiles.swapaxes(-1, -2).reshape(nsp, -1, nmu)
        _, singular, vectors = np.linalg.svd(samples, full_matrices=False)
        cutoff = np.finfo(np.float64).eps * max(samples.shape[-2:]) * singular[:, :1]
        width = int(np.max(np.sum(singular > cutoff, axis=-1)))
        rank = max(rank, width)
        bases.append(vectors.mT)
        factors.append(np.einsum("smr,svmk->svrk", vectors[:, :width].mT, joint))

    basis = np.zeros((len(faces), nsp, nmu, rank))
    size = nsp * nvp * rank
    if paired:
        hi, lo, centre = _reflection(nsp, nvp, rank)
        m = nvp // 2
        speed = np.repeat((velocity[:, nvp - m :] - velocity[:, :m][:, ::-1]).ravel() / 2, rank)
        correction = np.empty((len(faces), 2, len(hi), len(hi)))
    else:
        correction = np.empty((len(faces), size, size))
    if size:
        diagonal = np.repeat(velocity.ravel(), rank)
        for start in range(0, len(faces), 64):
            batch = slice(start, min(start + 64, len(faces)))
            count = batch.stop - start
            projected = np.zeros((count, nsp, nvp, rank, factors[start].shape[-1]))
            for i, face in enumerate(range(start, batch.stop)):
                width = factors[face].shape[-2]
                basis[face] = bases[face][..., :rank]
                projected[i, :, :, :width] = factors[face]
            col, row = np.split(projected.reshape(count, size, -1), 2, axis=-1)
            energy = np.eye(size) + col @ row.mT
            if paired:
                core = _even_odd_incoming(energy, speed, hi, lo, centre)
            else:
                signed = (2 * faces[batch, :1] - 1) * diagonal
                core = _characteristic_form(energy, signed)
                idx = np.arange(size)
                core[:, idx, idx] -= np.maximum(signed, 0)
            # The incoming energy form and the subtracted diagonal are
            # symmetric. Remove only the roundoff skew so CUDA can read
            # columns and JAX can reduce rows of the very same matrix.
            correction[batch] = (core + core.mT) / 2
    return basis, correction


def _forward(x, plus):
    face = _linked(x[..., 0, :, :], plus)
    return jnp.concatenate((x[..., 1:, :, :], face[..., None, :, :]), axis=-3)


def _backward(x, minus):
    face = _linked(x[..., -1:, :, :], minus)
    return jnp.concatenate((face, x[..., :-1, :, :]), axis=-3)


def _complete_windows(ns, sbp):
    # The validated links are reciprocal. Only one left and two right
    # windows can cross an open end of a block.
    i = jnp.arange(ns)[:, None, None]
    return ((i > 0) | (sbp["minus"] >= 0)) & ((i < ns - 2) | (sbp["plus"] >= 0))


def _third(x, sbp):
    """Undivided third differences with all four cells on the chain."""
    _, left, right, far = _neighbours(x, sbp)
    delta = (x - 2 * right + far) - (left - 2 * x + right)
    return jnp.where(_complete_windows(x.shape[-3], sbp), delta, 0)


def _third_transpose(y, sbp):
    """Apply the four adjoint taps directly, with zero flux outside the chain."""
    y = jnp.where(_complete_windows(y.shape[-3], sbp), y, 0)
    far, left, right, _ = _neighbours(y, sbp, zero_exterior=True)
    return (far - right) + 3 * (y - left)


def _characteristic_factors(columns, rows, speeds):
    """Split off the field-free subspace at each (species, v_parallel).

    The symmetric update C R^T to the identity has range in C and annihilates
    its orthogonal complement. Taking a separate basis Q for each mu block
    makes the direct sum of those ranges invariant under streaming too.
    Outside Q the penalty is simply the corresponding scalar speed weight.
    Store the correction to this diagonal on Q, including for deficient C.
    """
    ns, _, rank = columns.shape
    c = columns.reshape(ns, len(speeds), -1, rank)
    q, r = np.linalg.qr(c, mode="reduced")
    left = r.reshape(ns, -1, rank)
    right = (q.mT @ rows.reshape(c.shape)).reshape(left.shape)
    projected = np.repeat(speeds, q.shape[-1])
    energy = np.eye(len(projected)) + left @ right.mT
    correction = _characteristic_form(energy, projected[None], absolute=True)
    correction -= np.diag(abs(projected))
    return q, correction


@jax.jit
def _correction(left, right, basis, correction):
    """Apply the same real cell matrix to the two incident differences."""
    spatial = left.shape[-3:]
    groups, nmu, rank = basis.shape[:3]

    def project(v):
        grouped = v.reshape((groups, nmu) + spatial)
        projected = jnp.sum(basis * grouped[:, :, None], axis=1)
        return jnp.moveaxis(projected.reshape((-1,) + spatial), 0, -1)

    def lift(v):
        grouped = jnp.moveaxis(v, -1, 0).reshape((groups, rank) + spatial)
        return jnp.sum(basis * grouped[:, None], axis=2).reshape(left.shape)

    # Pack only the reduced vectors. The field-sized arrays stay in solver
    # order, and the real matrix is shared across all four real columns.
    complex_input = jnp.iscomplexobj(left)
    vectors = (left.real, left.imag, right.real, right.imag) if complex_input else (left, right)
    update = correction @ jnp.stack([project(v) for v in vectors], axis=-1)
    columns = [lift(update[..., i]) for i in range(len(vectors))]
    if complex_input:
        a, b, c, d = columns
        return jax.lax.complex(a, b), jax.lax.complex(c, d)
    return tuple(columns)


def _upwind_flux(d, sbp):
    """Average the two central cells' absolute forms on each third difference."""
    previous = _backward(d, sbp["minus"])
    left, right = _correction(d, previous, sbp["volume_basis"], sbp["volume_correction"])
    return jnp.abs(sbp["velocity"]) * d + (left + _forward(right, sbp["plus"])) / 2


def _upwind_rate(x, sbp):
    """Unit-strength characteristic upwind contribution to dg/dt for x = A h."""
    flux = _upwind_flux(_third(x, sbp), sbp)
    return -sbp["face_scale"] * _third_transpose(flux, sbp) / 64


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
    # Form the full velocity vectors only for the current mode, even at setup.
    root = np.sqrt(np.asarray(mass)).reshape(-1, ns).T[..., None]
    fz = np.asarray(fz)[..., 0, 0]
    vp = np.asarray(pre["field_vp"])[..., 0, 0]
    gyro = [np.asarray(pre["bessel"])]
    weights = [np.asarray(pre["phi_mu_weight"])]
    ell = np.asarray(_field_diagonal(pre, params)).reshape(ns, nx, ny)
    if params.nlbpar:
        gyro.append(np.asarray(pre["bpar_chi_factor"]))
        weights.append(np.asarray(pre["bpar_mu_weight"]))
    if params.nlapar:
        skin = np.asarray(pre["g2f_factor"])
        current = np.asarray(pre["apar_weight"])
        diag = np.asarray(pre["apar_diag"])

    def mode(ix, iy):
        X = np.stack([(fz * j[..., ix, iy]).reshape(-1, ns).T for j in gyro], axis=-1)
        rows = [w[..., ix, iy] / ell[:, ix, iy] for w in weights]
        Y = np.stack([(vp * row).reshape(-1, ns).T for row in rows], axis=1)
        mu_rows = np.stack([row.reshape(-1, ns).T for row in rows], axis=1)
        skin_col = current_row = None
        if params.nlapar:
            skin_col = skin[..., ix, iy].reshape(-1, ns).T[..., None] * root
            ampere = current[..., ix, iy] / diag[:, ix, iy]
            current_row = ampere.reshape(-1, ns).T[..., None] / root
        c, r = _metric_factors(root * X, Y.swapaxes(1, 2) / root, skin_col, current_row)
        return np.eye(len(rows)) + Y @ X, mu_rows, c, r

    return mode


def _sampled_face_geometry(geometry, trace):
    """Reconstruct geometry on both faces of a cell-centred SBP block."""
    offsets = np.arange(len(trace))
    indices = np.stack((offsets, -1 - offsets))
    bn = np.asarray(geometry["bn"], dtype=np.float64)[indices]
    ffun = np.asarray(geometry["ffun"], dtype=np.float64)[indices]
    gyy, gyx, gxx = np.moveaxis(np.asarray(geometry["little_g"], dtype=np.float64)[indices], -1, 0)

    def positive_face(values, name):
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"SBP face reconstruction requires finite positive {name} samples")
        with np.errstate(over="ignore"):
            result = np.exp(np.log(values) @ trace)
        if not np.all(np.isfinite(result) & (result > 0)):
            raise ValueError(f"Reconstructed {name} is outside the floating-point range")
        return result

    # k_perp^2 = residual * ky^2 + gxx * (kx + shear * ky)^2.
    # Extrapolating the two positive factors in log coordinates preserves
    # definiteness even when the off-diagonal shear changes rapidly.
    radial = positive_face(gxx, "radial metric")
    shear = gyx / gxx
    residual = positive_face(gyy - gyx * shear, "perpendicular Schur complement")
    shear_face = shear @ trace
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
    # The parallel quadrature (including its field mask) is identical on faces.
    even_face = {**face, "intvp": jnp.ones(1)}
    if params.adiabatic_electrons:
        bessel, fmax = bessel[0], fmax[0]
        scalars = ("phi_tmp", "phi_de", "phi_tmp_e", "phi_de_e", "phi_signz")
        pre = {key: cell_pre[key] for key in scalars}
        pre["phi_gamma"] = i0e(b[0])
        pre["phi_mu_weight"] = _adiabatic_charge_weight(
            params.signz,
            params.de,
            face["intmu"].reshape(-1, 1, 1, 1),
            even_face["intvp"].reshape(-1, 1, 1, 1, 1),
            bessel,
            bn,
        )
    elif params.nlbpar:
        pre = precompute_bpar(even_face, params, {"bessel": bessel})
        pre["phi_mu_weight"] = pre.pop("phi_weight")
        pre["bpar_mu_weight"] = pre.pop("bpar_weight")
    else:
        weight, diag = _kinetic_phi_weights(even_face, bessel, b)
        pre = {"phi_mu_weight": weight, "phi_diag": diag}
    pre["field_vp"] = cell_pre["field_vp"]
    pre["bessel"] = bessel
    if params.nlapar:
        pre.update(apar_response(face, params, bessel, fmax))
    return _mode_response(pre, params, *_kinetic_metric(face, params, fmax))


def _field_data(geometry, pre, params, sbp, paired):
    """Build volume Woodbury solves and characteristic penalties at true open ends."""
    mass, fz = sbp["mass"], sbp["maxwell"]
    shape = np.broadcast_shapes(mass.shape, pre["bessel"].shape)
    ns, nx, ny = shape[-3:]
    nvp, nmu = shape[-5:-3]
    velocity = np.asarray(sbp["velocity"]).reshape(-1, nvp)
    cells = _mode_response(pre, params, mass, fz)
    if params.adiabatic_electrons:
        inv_ell = np.asarray(1 / _field_diagonal(pre, params)).reshape(ns, nx, ny)
        surface_diag = np.asarray(
            pre["phi_tmp_e"] / pre["phi_de_e"] - jnp.sum(pre["phi_corr_weight"], axis=2)
        ).reshape(nx, ny)
        average = np.asarray(pre["phi_ints"]).reshape(ns)
        sbp["average"] = average[:, None, None]
        sbp["zonal_lift"] = np.zeros((ns, nx, ny))

    speeds = velocity.ravel()
    groups = len(speeds)
    rank = min(nmu, 1 + int(params.nlbpar) + int(params.nlapar))
    if params.sbp_damping == "upwind":
        sbp["volume_basis"] = np.zeros((groups, nmu, rank, ns, nx, ny))
        sbp["volume_correction"] = np.zeros((ns, nx, ny, groups * rank, groups * rank))
    rows = np.zeros((1 + int(params.nlbpar), velocity.shape[0] * nmu, ns, nx, ny))
    geometry_ky = np.asarray(pre["ky_b"]).ravel()
    for ix, iy in np.ndindex(nx, ny):
        if not sbp["active"][ix, iy]:
            continue
        matrix, mu_rows, c, r = cells(ix, iy)
        _validate_cells(c, r)
        if params.sbp_damping == "upwind":
            basis, correction = _characteristic_factors(c, r, speeds)
            sbp["volume_basis"][..., ix, iy] = np.moveaxis(basis, 0, -1)
            sbp["volume_correction"][:, ix, iy] = correction
        rows[..., ix, iy] = np.moveaxis(np.linalg.solve(matrix, mu_rows), 0, -1)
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
    open_faces = (np.stack((sbp["minus"], sbp["plus"])) < 0) & sbp["active"]
    faces = np.argwhere(open_faces).astype(np.int32)
    endpoints = _endpoint_response(geometry, params, pre, sbp["trace"]) if len(faces) else None
    basis, correction = _face_factors(faces, endpoints, velocity, nmu, paired)
    face_slot = np.full((2, nx, ny), -1, dtype=np.int32)
    face_slot[tuple(faces.T)] = np.arange(len(faces))
    sbp.update(
        inverse_rows=rows.reshape((len(rows),) + pre["phi_mu_weight"].shape),
        faces=faces,
        face_slot=face_slot,
        mu_basis=basis,
    )
    sbp["face_even_odd" if paired else "face_correction"] = correction


def _paired_velocity(geometry):
    """Whether the parallel velocity nodes and weights are reflection symmetric."""
    w = np.asarray(geometry["intvp"])
    v = np.asarray(geometry["vpgr"])
    tolerance = 8 * np.finfo(float).eps * np.max(abs(v))
    return np.array_equal(w, w[::-1]) and np.allclose(v, -v[::-1], atol=tolerance, rtol=0)


def precompute_sbp_parallel(geometry, params, pre):
    """Concrete, one-time metric validation and face eigensolves before time stepping."""
    ns = len(geometry["ints"])
    paired = _paired_velocity(geometry)
    ds = pre["sgr_dist"]
    norm = ds * block_weights(params.parallel_closure, ns)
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
        raise ValueError("SBP damping requires nonnegative disp_par")

    sbp = {
        **_parallel_stencil(params.parallel_closure, norm, minus, plus),
        "active": np.asarray(active),
        "mass": mass,
        "maxwell": fz,
        "velocity": velocity,
        "amplitude": np.sqrt(mass * scale),
    }
    _field_data(geometry, pre, params, sbp, paired)
    if plus.shape[1] > 1:
        # pad only the indices for the fixed-width cfl map.
        face_ky = sbp["faces"][:, 2]
        by_ky = [np.flatnonzero(face_ky == iy) for iy in range(plus.shape[1])]
        slots = np.full((len(by_ky), max(map(len, by_ky))), -1, dtype=np.int32)
        for iy, indices in enumerate(by_ky):
            slots[iy, : len(indices)] = indices
        sbp["ky_face_indices"] = slots
    sbp = jax.tree.map(jnp.asarray, sbp)
    _volume_factors(geometry, params, pre, sbp, paired)
    if params.nlapar:
        # A_parallel is constant in velocity, so M(g + K A) = M(g) + M(K) A.
        moments = sbp_moments(pre["g2f_factor"], {**dict(pre.items()), "sbp": sbp})
        for key, value in zip(SKIN_KEYS, moments):
            if value is not None:
                sbp[key] = value
    return sbp


def slice_sbp_ky(sbp, iky):
    """Restrict the precomputed operator and its physical face penalties to one ky."""
    block = dict(sbp)
    if sbp.get("origin") is not None:
        origin = sbp["origin"]
        block["origin"] = {**origin, "iy": 0, "present": origin["iy"] == iky}
    for key in (
        "minus",
        "plus",
        "active",
        "inverse_rows",
        "stream_gradient",
        "z_response",
        "zonal_lift",
        "volume_basis",
        *SKIN_KEYS,
    ):
        if key in block:
            block[key] = jax.lax.dynamic_slice_in_dim(sbp[key], iky, 1, axis=-1)
    if "link_matrix" in sbp:
        # The CFL map needs a fixed size even when different ky have
        # different link counts. Use the local kx as the slot, masking open ends.
        minus, plus = block["minus"], block["plus"]
        ix = jnp.arange(len(minus), dtype=jnp.int32)
        block["link_pairs"] = jnp.stack((ix, jnp.maximum(minus[:, 0], 0), jnp.zeros_like(ix)))
        block["link_slot"] = jnp.stack((jnp.where(minus >= 0, ix[:, None], -1), plus))
    if "volume_correction" in sbp:
        block["volume_correction"] = jax.lax.dynamic_slice_in_dim(
            sbp["volume_correction"], iky, 1, axis=2
        )
    slots = block.pop("ky_face_indices")[iky]
    indices = jnp.maximum(slots, 0)
    block["faces"] = sbp["faces"][indices].at[:, 2].set(0)
    for key in ("mu_basis", "face_correction", "face_even_odd"):
        if key in sbp:
            block[key] = sbp[key][indices]
    face_slot = jax.lax.dynamic_slice_in_dim(sbp["face_slot"], iky, 1, axis=-1)
    if slots.shape[0] == 0:
        block["face_slot"] = face_slot
        return block
    # padded entries are never picked by the local slot map.
    match = (face_slot[..., None] == slots) & (slots >= 0)
    block["face_slot"] = jnp.where(jnp.any(match, -1), jnp.argmax(match, -1), -1).astype(jnp.int32)
    return block


def _gyro_field(phi, bpar, pre):
    psi = pre["bessel"] * phi
    if bpar is not None:
        psi = psi + pre["bpar_chi_factor"] * bpar
    return psi


def _velocity_window(x):
    """Five parallel-velocity neighbours with zero exterior samples."""
    pad = [(0, 0)] * x.ndim
    pad[-5] = (2, 2)
    ext = jnp.pad(x, pad)
    return tuple(jax.lax.slice_in_dim(ext, i, i + x.shape[-5], axis=-5) for i in range(5))


def _volume_factors(geometry, params, pre, sbp, paired):
    """Separate v from the Fourier grid in the skew, adjoint and damping coefficients."""
    fz = sbp["maxwell"]
    metric = sbp["mass"] * sbp["norm"]
    trap = pre["utrap"] / pre["dvp"]
    # D_v is antisymmetric even on the first and last rows (zero extension).
    # Fold (L - W^-1 L^T W)/2 into four taps. Keep the centre for D4.
    skew = jnp.stack(
        [
            0.5 * c * (trap + neighbour / metric)
            for c, neighbour in zip(VPAR_D1, _velocity_window(metric * trap))
        ]
    )
    window = _velocity_window(fz)
    lf = trap * sum(c * x for c, x in zip(VPAR_D1, window) if c)
    sbp["skew_lift"] = sum(c * x for c, x in zip(skew, window)) - 0.5 * lf
    sbp["skew_taps"] = skew

    # F = exp(-v^2) F0. Apply the actual linked derivative before multiplying
    # by the receiving cell's gyroaverage. No (v,mu,s,kx,ky) table is needed.
    v = np.asarray(geometry["vpgr"]).reshape(-1, 1, 1, 1, 1)
    envelope = np.exp(-(v**2))
    pivot = int(np.argmax(envelope.ravel()))

    def factor(table, profile):
        base = np.take(np.asarray(table), [pivot], axis=-5) / profile[pivot]
        if not np.allclose(table, profile * base, rtol=2e-13, atol=0):
            raise ValueError("SBP requires separable parallel velocity factors")
        return jnp.asarray(base)

    f0 = factor(fz, envelope)
    sbp["stream_gradient"] = _derivative(f0, sbp)
    sbp["stream_v"] = -pre["upar"] * envelope
    # Z^T W (f + F psi) uses one v sum of f and this precontracted response.
    sbp["z_response"] = jnp.sum(metric * fz * sbp["stream_v"], axis=-5, keepdims=True) * sbp[
        "stream_gradient"
    ] - jnp.sum(metric * fz * lf, axis=-5, keepdims=True)
    # A shared profile sees only the presence of a link on its side of the block.
    # Preserve the full contraction on asymmetric imported velocity grids.
    if paired:
        sbp["paired_vp"] = pre["field_vp"][(len(v) + 1) // 2 :]
    for key, link in (("t_open", -1), ("t_link", 0)):
        links = np.full((1, 1), link, dtype=np.int32)
        block = dict(sbp, minus=links, plus=links)
        if "link_matrix" in sbp:
            block.update(_link_indices(links))
        g = _derivative(f0, block)
        t = metric * (sbp["stream_v"] * g - lf)
        sbp[key] = t[..., (len(v) + 1) // 2 :, :, :, :, :] if paired else t
    sbp["inv_metric"] = 1 / metric
    sbp["face_scale"] = sbp["amplitude"] * sbp["inv_metric"]

    if params.sbp_damping == "upwind":
        return
    vp_mass = np.asarray(geometry["intvp"]).reshape(v.shape) / envelope
    mass0 = factor(sbp["mass"], vp_mass)
    speed = np.asarray(pre["abs_dum2_par"])
    if abs(params.idisp) == 1:
        # Use the largest speed, including on grids with a zero node.
        far = int(np.argmax(abs(v.ravel())))
        speed0 = np.take(speed, [far], axis=-5) / abs(v[far])
        if not np.allclose(speed, speed0 * abs(v), rtol=2e-13, atol=0):
            raise ValueError("SBP requires a separable absolute damping speed")
        sbp["speed_v"] = jnp.asarray(abs(v))
    else:
        speed0 = factor(speed, np.ones_like(v))
    # Include the adjacent block's final/first row in the two-cell halo.
    # An open end removes both the exterior row and the boundary row.
    c = mass0 * speed0
    c = jnp.concatenate((c[..., -1:, :, :], c, c[..., :1, :, :]), axis=-3)
    sbp["curvature_rows"] = c
    sbp["inv_mu"] = 1 / (mass0 * sbp["norm"])

    # Cancel sqrt(w_v / E_v) between the streaming amplitudes and the metric.
    a = factor(sbp["amplitude"], np.sqrt(vp_mass))
    _streaming_taps(sbp, a, f0)
    sbp["velocity_envelope"] = sbp["velocity"] * envelope


def _streaming_taps(sbp, a, f0):
    """Align the sparse block rows with the four off-centre curvature taps."""
    columns = np.asarray(sbp["columns"])
    offsets = columns - np.arange(columns.shape[1])
    wide = (abs(offsets) > 2) & (np.asarray(sbp["weights"])[..., 0, 0] != 0)
    masks = [offsets == k for k in (-2, -1, 1, 2)]
    if wide.any():
        # The 4-2 closure has at most one extra column per row.
        if np.any(wide.sum(axis=0) > 1):
            raise ValueError("SBP block has more than one wide tap in a row")
        sbp["wide"] = jnp.asarray(
            np.arange(columns.shape[1]) + np.where(wide, offsets, 0).sum(axis=0),
            dtype=jnp.int32,
        )
        masks.append(wide)

    def gather(x):
        return jnp.moveaxis(x[..., columns, :, :], -4, 0)

    weights = sbp["weights"].reshape((len(columns),) + (1,) * (a.ndim - 3) + a.shape[-3:])
    stream = a * sbp["inv_mu"] * weights * gather(a)
    if "link_matrix" not in sbp:
        # Velocity-independent factors for the CUDA trace lift.
        sbp["sat_source"] = a * f0
        sbp["sat_lift"] = a * sbp["inv_mu"]
    sbp["field_taps"] = stream * gather(f0)
    sbp["stream_sum"] = jnp.sum(stream, axis=0)
    sbp["stream_taps"] = jnp.stack(
        [jnp.sum(stream * mask.reshape(weights.shape), axis=0) for mask in masks]
    )


def _surface(fields, sbp, *, transpose=False):
    """Apply U or U^T to even fields. Only adiabatic phi has a surface term."""
    if "zonal_lift" not in sbp:
        return fields
    left, right = sbp["zonal_lift"], sbp["average"]
    if transpose:
        left, right = right, left
    return fields + left * jnp.sum(right * fields, axis=-3, keepdims=True)


def _project(q, pre):
    """Apply U R to a v-integrated argument and gyroaverage the even fields."""
    sbp = pre["sbp"]
    fields = jnp.sum(sbp["inverse_rows"] * q, axis=tuple(range(1, q.ndim - 2)))
    return _project_lift(fields, pre)


def _project_lift(fields, pre):
    """Apply the surface correction and lift the projected fields."""
    fields = _surface(fields, pre["sbp"])
    return _gyro_field(fields[0], fields[1] if len(fields) == 2 else None, pre)


def sbp_moments(df, pre):
    """Contract the even field, odd adjoint and optional speed weights over velocity."""
    sbp = pre["sbp"]
    q = even_moment(df, pre)
    odd = df
    if "paired_vp" in sbp:
        hi, lo = velocity_pairs(df)
        odd = hi - lo
    first = jnp.arange(df.shape[-3])[:, None, None] < df.shape[-3] // 2
    linked = jnp.where(first, sbp["minus"], sbp["plus"]) >= 0
    weight = jnp.where(linked, sbp["t_link"], sbp["t_open"])
    t = parallel_moment(odd, weight)
    speed_q = even_moment(df, pre, sbp["speed_v"]) if "speed_v" in sbp else None
    return q, t, speed_q


def skin_moments(moments, apar, sbp):
    """Moments of physical f = g + K A_parallel from those of the evolved g."""
    return tuple(None if m is None else m + sbp[k] * apar for m, k in zip(moments, SKIN_KEYS))


def _adjoint_response(t, psi, pre):
    """Velocity-independent part of the adjoint lift."""
    sbp = pre["sbp"]
    t = t + sbp["z_response"] * psi
    axes = tuple(range(t.ndim - 3))
    fields = [jnp.sum(pre["bessel"] * t, axis=axes)]
    if "bpar_mu_weight" in pre:
        fields.append(jnp.sum(pre["bpar_chi_factor"] * t, axis=axes))
    return _adjoint_lift(jnp.stack(fields), sbp)


def _adjoint_lift(fields, sbp):
    """Apply the transposed surface correction and inverse rows."""
    dual = _surface(fields, sbp, transpose=True)
    return sum(row * u for row, u in zip(sbp["inverse_rows"], dual))


def _even_odd_apply(blocks, x):
    """Apply even and odd corrections to mirrored velocity pairs, zero at centre nodes."""
    nface, nsp, nvp, rank = x.shape
    m = nvp // 2
    hi, lo = x[:, :, nvp - m :], jnp.flip(x[:, :, :m], axis=2)
    pairs = jnp.stack((hi + lo, hi - lo), axis=1).reshape(nface, 2, -1)
    y = 0.5 * jnp.einsum("fpij,fpj->fpi", blocks, pairs).reshape(nface, 2, nsp, m, rank)
    even, odd = y[:, 0], y[:, 1]
    centre = jnp.zeros_like(x[:, :, m : nvp - m])
    return jnp.concatenate((jnp.flip(even - odd, axis=2), centre, even + odd), axis=2)


def _face_values(left, right, sbp):
    """Gather the open traces with an explicit species axis."""
    planes = jnp.moveaxis(jnp.stack((left, right)), (-2, -1), (1, 2))
    side, ix, iy = sbp["faces"].T
    nface, nsp, nmu, _ = sbp["mu_basis"].shape
    return planes[side, ix, iy].reshape(nface, nsp, -1, nmu)


def _face_correction(values, sbp):
    """Project traces onto the magnetic moment basis and apply the characteristic core."""
    reduced = jnp.einsum("fsmr,fsvm->fsvr", sbp["mu_basis"], values)
    if "face_even_odd" in sbp:
        return _even_odd_apply(sbp["face_even_odd"], reduced)
    flat = reduced.reshape(len(values), -1)
    return jnp.einsum("fij,fj->fi", sbp["face_correction"], flat).reshape(reduced.shape)


def _face_penalties(left, right, sbp):
    """Apply characteristic penalties in trace space and return one plane per side."""
    if sbp["faces"].shape[0] == 0:
        return jnp.zeros_like(left), jnp.zeros_like(right)
    values = _face_values(left, right, sbp)
    side = sbp["faces"][:, 0]
    normal = (2 * side - 1)[:, None, None, None]
    velocity = sbp["velocity"].reshape(values.shape[1], -1, 1)
    penalties = jnp.maximum(normal * velocity, 0) * values
    basis = sbp["mu_basis"]
    if basis.shape[-1]:
        penalties += jnp.einsum("fsmr,fsvr->fsvm", basis, _face_correction(values, sbp))
    penalties = penalties.reshape((len(side),) + left.shape[:-2])
    slot = sbp["face_slot"]
    picked = jnp.moveaxis(penalties[jnp.maximum(slot, 0)], (1, 2), (-2, -1))
    open_face = (slot >= 0).reshape((2,) + (1,) * (left.ndim - 2) + slot.shape[1:])
    return jnp.where(open_face, picked, 0)


def _neighbours(f, sbp, *, zero_exterior=False):
    """Four off-centre samples along reciprocal links."""
    minus, plus = sbp["minus"], sbp["plus"]
    left = _linked(f[..., -2:, :, :], minus)
    right = _linked(f[..., :2, :, :], plus)
    if zero_exterior:
        # The transpose uses unweighted taps. Forward windows and curvature
        # already mask invalid samples with their row or tap coefficients.
        left = jnp.where(minus >= 0, left, 0)
        right = jnp.where(plus >= 0, right, 0)
    fm2 = jnp.concatenate((left, f[..., :-2, :, :]), axis=-3)
    fm1 = jnp.concatenate((left[..., 1:, :, :], f[..., :-1, :, :]), axis=-3)
    fp1 = jnp.concatenate((f[..., 1:, :, :], right[..., :1, :, :]), axis=-3)
    fp2 = jnp.concatenate((f[..., 2:, :, :], right), axis=-3)
    return fm2, fm1, fp1, fp2


def _curvature_taps(sbp):
    """Off-diagonal entries of -Delta^T C Delta with missing rows zeroed."""
    minus, plus = sbp["minus"], sbp["plus"]
    c = sbp["curvature_rows"]
    rows = jnp.arange(c.shape[-3])[:, None, None]
    valid = ((rows >= 2) | (minus >= 0)) & ((rows < len(rows) - 2) | (plus >= 0))
    c = jnp.where(valid, c, 0)
    cm, cc, cp = c[..., :-2, :, :], c[..., 1:-1, :, :], c[..., 2:, :, :]
    return -cm, 2 * (cm + cc), 2 * (cc + cp), -cp


def _curvature_rate(f, sbp):
    taps = zip(_curvature_taps(sbp), _neighbours(f, sbp))
    return sum(c * (x - f) for c, x in taps) * sbp["inv_mu"]


def _streaming_traces(f, psi, sbp):
    """Trace the scaled energy variable from the physical distribution."""

    def sample(i):
        row = f[..., i, :, :]
        return sbp["amplitude"][..., i, :, :] * (
            row + sbp["maxwell"][..., i, :, :] * psi[..., i, :, :]
        )

    return _traces(sample, sbp["trace"])


def _streaming_field(psi, sbp):
    return sum(c * psi[..., j, :, :] for c, j in zip(sbp["field_taps"], sbp["columns"]))


def _spatial_taps(sbp, damping):
    """Combine the four common streaming and curvature coefficients."""
    d = damping * sbp.get("speed_v", 1.0) * sbp["inv_mu"]
    return tuple(
        sbp["velocity"] * s + d * c for s, c in zip(sbp["stream_taps"][:4], _curvature_taps(sbp))
    )


def _spatial_rate(f, psi, sbp, damping):
    """Combine the block streaming and linked damping stencils on physical f."""
    traces = _streaming_traces(f, psi, sbp)
    if "link_matrix" in sbp:
        x = sbp["amplitude"] * (f + sbp["maxwell"] * psi)
        penalty = _lift(*_face_penalties(*traces, sbp), sbp["trace"], f.shape[-3])
        faces = sbp["face_scale"] * (sbp["velocity"] * _link_correction(x, sbp) - penalty)
    else:
        jumps = _face_jumps(traces, sbp, streaming=True)
        faces = sbp["face_scale"] * _lift(*jumps, sbp["trace"], f.shape[-3])
    field = _streaming_field(psi, sbp)
    v = sbp["velocity"]
    # Restore the row sum of streaming after writing both stencils in differences.
    rate = (v * sbp["stream_sum"]) * f
    for tap, neighbour in zip(_spatial_taps(sbp, damping), _neighbours(f, sbp)):
        rate += tap * (neighbour - f)
    if "wide" in sbp:
        rate += v * sbp["stream_taps"][4] * (f[..., sbp["wide"], :, :] - f)
    return rate + sbp["velocity_envelope"] * field + faces


def sbp_parallel_rhs(df, phi, bpar, params, pre, moments):
    """SBP transport, trapping and dissipation on physical stage f and its moments."""
    sbp = pre["sbp"]
    q, t, speed_q = moments
    psi = _gyro_field(phi, bpar, pre)
    if params.sbp_damping == "upwind":
        x = sbp["amplitude"] * (df + sbp["maxwell"] * psi)
        traces = _traces(lambda i: x[..., i, :, :], sbp["trace"])
        penalty = _lift(*_face_penalties(*traces, sbp), sbp["trace"], x.shape[-3])
        orbit = sbp["face_scale"] * (sbp["velocity"] * _derivative_numerator(x, sbp) - penalty)
        orbit += params.disp_par * _upwind_rate(x, sbp)
    else:
        orbit = _spatial_rate(df, psi, sbp, params.disp_par / 12)

    # Apply the skew stencil to f, folding its action on F psi into the lift.
    # D4 acts on f alone and uses the same five samples.
    diss = params.disp_vp * pre["abs_dum2_vp"] / pre["dvp"]
    local = sum(
        (k + c * diss) * u for k, c, u in zip(sbp["skew_taps"], VPAR_D4, _velocity_window(df))
    )
    lift = sbp["skew_lift"] + 0.5 * sbp["stream_v"] * sbp["stream_gradient"]
    adjoint = pre["field_vp"] * _adjoint_response(t, psi, pre)
    result = orbit + local + lift * psi - 0.5 * adjoint * sbp["inv_metric"]
    if params.sbp_damping == "upwind" or (
        isinstance(params.disp_par, (int, float)) and params.disp_par == 0
    ):
        return result

    # The spatial operator commutes with the v sum, but not with the mu sum,
    # gyroaverage, geometry factors or the zonal surface solve.
    if "speed_v" in sbp:
        q = speed_q
    projected = _project(_curvature_rate(q, sbp), pre)
    return result - (params.disp_par / 12) * sbp["maxwell"] * projected
