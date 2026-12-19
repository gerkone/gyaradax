"""Common-norm SBP-SAT parallel transport and field-coupled volume damping.

The last three axes are always (s, kx, ky). Every Fourier plane shares the
same block norm. Only physical ends carry field-coupled characteristic penalties.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import i0e
from jax.sharding import NamedSharding, PartitionSpec

from gyaradax import sharding
from gyaradax.core.config import ParallelClosure, SBPDamping
from gyaradax.core.sbp import SBPCoefficients, SBPStencil, UpwindFactors
from gyaradax.core.state import FieldCoefficients, GKPre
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


def block_weights(ns: int):
    if ns < 8:
        raise ValueError(f"SBP requires ns >= 8 per block, got {ns}")
    end = np.array([433, 285, 451, 367]) / 384
    return np.r_[end, np.ones(ns - 2 * len(end)), end[::-1]]


def _centred_upper(n):
    """Strict upper triangle of the centred fourth-order stencil."""
    return np.diag(np.full(n - 1, VPAR_D1[3]), 1) + np.diag(np.full(n - 2, VPAR_D1[4]), 2)


def _boundary_rows():
    """Left closure rows of Q = S + (t_R t_R^T - t_L t_L^T)/2."""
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
    w = np.roll(block_weights(8), 4)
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
    return np.array([ix, previous, iy], dtype=np.int32), slots


def _parallel_stencil(scheme: ParallelClosure, norm, minus, plus) -> SBPStencil[np.ndarray]:
    """Assemble the derivative used by streaming, the orbit adjoint and the origin."""
    rows, trace = _boundary_rows()
    columns, weights = _block_stencil(rows, len(norm))
    matrix = pairs = slots = None
    if scheme == ParallelClosure.SBP_4_2_LINKED:
        matrix = _link_matrix(rows)
        pairs, slots = _link_indices(minus)
    return SBPStencil(
        norm=norm[:, None, None], minus=minus, plus=plus, trace=trace,
        columns=columns, weights=weights, link_matrix=matrix, link_pairs=pairs, link_slot=slots,
    )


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
    minus, plus = sbp.minus, sbp.plus
    left, right = (jnp.broadcast_to(z, z.shape[:-2] + plus.shape) for z in (left, right))
    jump_left = jnp.where(minus >= 0, left - _linked(right, minus), 0) / 2
    jump_right = jnp.where(plus >= 0, _linked(left, plus) - right, 0) / 2
    if streaming:
        velocity = sbp.velocity[..., 0, :, :]
        penalty_left, penalty_right = _face_penalties(left, right, sbp)
        jump_left = velocity * jump_left - penalty_left
        jump_right = velocity * jump_right - penalty_right
    return jump_left, jump_right


def _link_correction(x, sbp):
    """Replace the two open closures at each connected face in Q coordinates."""
    ix, previous, iy = sbp.link_pairs
    if ix.size == 0:
        return jnp.zeros(sbp.plus.shape, dtype=x.dtype)
    x = jnp.broadcast_to(x, x.shape[:-2] + sbp.plus.shape)
    matrix = sbp.link_matrix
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
    left, right = sbp.link_slot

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

    taps = zip(sbp.columns, sbp.weights)
    numerator = sum(c * sample(i) for i, c in taps)
    if sbp.link_matrix is not None:
        return numerator + _link_correction(x, sbp)
    jumps = _face_jumps(_traces(sample, sbp.trace), sbp, streaming=False)
    return numerator + _lift(*jumps, sbp.trace, len(sbp.norm))


def _derivative[T: (np.ndarray, jax.Array)](x: T, sbp: SBPStencil[T]):
    """Apply the SBP derivative including reciprocal links."""
    return _derivative_numerator(x, sbp) / sbp.norm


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
    reflection = None
    if paired:
        hi, lo, centre = _reflection(nsp, nvp, rank)
        m = nvp // 2
        speed = np.repeat((velocity[:, nvp - m :] - velocity[:, :m][:, ::-1]).ravel() / 2, rank)
        reflection = speed, hi, lo, centre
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
            if reflection is not None:
                core = _even_odd_incoming(energy, *reflection)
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
    face = jnp.where(plus >= 0, _linked(x[..., :1, :, :], plus), 0)
    return jnp.concatenate((x[..., 1:, :, :], face), axis=-3)


def _backward(x, minus):
    face = jnp.where(minus >= 0, _linked(x[..., -1:, :, :], minus), 0)
    return jnp.concatenate((face, x[..., :-1, :, :]), axis=-3)


def _complete_windows(ns, sbp):
    # The validated links are reciprocal. Only one left and two right
    # windows can cross an open end of a block.
    i = jnp.arange(ns)[:, None, None]
    return ((i > 0) | (sbp.minus >= 0)) & ((i < ns - 2) | (sbp.plus >= 0))


def _third(x, sbp):
    """Undivided third differences with all four cells on the chain."""
    minus, plus = sbp.minus, sbp.plus
    l1 = _linked(x[..., -1:, :, :], minus)
    r2 = _linked(x[..., :2, :, :], plus)
    xm1 = jnp.concatenate((l1, x[..., :-1, :, :]), axis=-3)
    xp1 = jnp.concatenate((x[..., 1:, :, :], r2[..., :1, :, :]), axis=-3)
    xp2 = jnp.concatenate((x[..., 2:, :, :], r2), axis=-3)
    return jnp.where(_complete_windows(x.shape[-3], sbp), -xm1 + 3 * x - 3 * xp1 + xp2, 0)


def _third_transpose(y, sbp, *, masked=False):
    """Apply the four adjoint taps directly, with zero flux outside the chain."""
    if not masked:
        y = jnp.where(_complete_windows(y.shape[-3], sbp), y, 0)
    minus, plus = sbp.minus, sbp.plus
    l2 = jnp.where(minus >= 0, _linked(y[..., -2:, :, :], minus), 0)
    r1 = jnp.where(plus >= 0, _linked(y[..., :1, :, :], plus), 0)
    fm2 = jnp.concatenate((l2, y[..., :-2, :, :]), axis=-3)
    fm1 = jnp.concatenate((l2[..., 1:, :, :], y[..., :-1, :, :]), axis=-3)
    fp1 = jnp.concatenate((y[..., 1:, :, :], r1), axis=-3)
    return (fm2 - fp1) + 3 * (y - fm1)


def _zolotarev_inv_sqrt(a, b, tol=1e-14):
    """Zolotarev rational poles and weights for x^(-1/2) on [a, b]."""
    a, b = float(a), float(b)
    if b / a < 1.0 + 1e-12:
        return np.array([np.sqrt(a)]), np.array([2.0 * np.sqrt(a)])
    kp = np.sqrt(a / b)

    def agm(x, y):
        for _ in range(60):
            x, y = 0.5 * (x + y), np.sqrt(x * y)
            if abs(x - y) <= 1e-16 * x:
                break
        return x

    k = np.sqrt(1.0 - a / b)
    kk = 0.5 * np.pi / agm(1.0, kp)
    kp_int = 0.5 * np.pi / agm(1.0, k)
    ratio = kk / kp_int
    count = max(4, int(np.ceil(kk * np.log(4.0 / tol) / (np.pi**2))) + 2)
    r = np.arange(1, 2 * count) / (2 * count)
    sc = np.empty(len(r))
    # evaluate sn/cn via modular theta series in the complementary nome to avoid 1 - a/b loss
    for idx, ri in enumerate(r):
        if ri <= 0.5:
            num = 0.0
            for n in range(14):
                p = n + 0.5
                num += ((-1) ** n) * (
                    np.exp(-np.pi * ratio * (p * p - p * ri))
                    - np.exp(-np.pi * ratio * (p * p + p * ri))
                )
            den = 1.0
            for n in range(1, 14):
                den += ((-1) ** n) * (
                    np.exp(-np.pi * ratio * (n * n - n * ri))
                    + np.exp(-np.pi * ratio * (n * n + n * ri))
                )
            sc[idx] = (num / den) / np.sqrt(kp)
        else:
            sc[idx] = 1.0 / (kp * sc[len(r) - 1 - idx])
    c = a * (sc**2)
    poles = c[0::2]
    zeros = c[1::2]
    res = np.empty(count)
    for idx in range(count):
        pk = poles[idx]
        res[idx] = np.prod((zeros - pk) / (np.delete(poles, idx) - pk))
    xs = np.geomspace(a, b, 500)
    vals = np.sqrt(xs) * np.sum(res[:, None] / (xs[None, :] + poles[:, None]), axis=0)
    scale = 2.0 / (vals.min() + vals.max())
    return np.sqrt(poles), scale * res


def _upwind_factors(geometry, pre, params, sbp, paired):
    """Build low-rank mu bases, cell couplings and Zolotarev pole tables for upwinding."""
    mass = np.asarray(sbp.mass)
    fz = np.asarray(sbp.maxwell)
    shape = np.broadcast_shapes(mass.shape, pre.species.bessel.shape)
    ns, nx, ny = shape[-3:]
    nvp, nmu = shape[-5:-3]
    nsp = 1 if params.physics.adiabatic_electrons else shape[0]
    vel = np.asarray(sbp.velocity).reshape(nsp, nvp)
    v_full = np.asarray(geometry["vpgr"]).ravel()
    field_vp = np.asarray(pre.fields.field_vp).ravel()
    intvp = np.asarray(geometry["intvp"]).ravel()
    env = np.exp(-(v_full**2))

    # separate the common v_parallel envelope from the per-cell magnetic-moment profiles
    pivot = int(np.argmax(env))
    mass0 = np.take(mass, pivot, axis=-5) * (env[pivot] / intvp[pivot])
    fz0 = np.take(fz, pivot, axis=-5) / env[pivot]
    root_mu = np.sqrt(mass0).reshape(nsp, nmu, ns, 1, 1)
    fz0 = fz0.reshape(nsp, nmu, ns, 1, 1)

    bessel = np.asarray(pre.species.bessel).reshape(nsp, nmu, ns, nx, ny)
    phi_w = np.asarray(pre.fields.phi_mu_weight).reshape(nsp, nmu, ns, nx, ny)
    ell = np.asarray(_field_diagonal(pre, params)).reshape(1, 1, ns, nx, ny)

    x_list = [root_mu * fz0 * bessel]
    y_list = [(phi_w / ell) / root_mu]
    if params.physics.nlbpar:
        bpar_chi = np.asarray(pre.fields.bpar_chi_factor).reshape(nsp, nmu, ns, nx, ny)
        bpar_w = np.asarray(pre.fields.bpar_mu_weight).reshape(nsp, nmu, ns, nx, ny)
        x_list.append(root_mu * fz0 * bpar_chi)
        y_list.append((bpar_w / ell) / root_mu)

    active = np.asarray(sbp.active).reshape(1, 1, 1, nx, ny)
    v0 = np.where(active, x_list[0], 0.0)
    n0 = np.linalg.norm(v0, axis=1, keepdims=True)
    q0 = np.where(n0 > 0, v0 / np.where(n0 > 0, n0, 1.0), 0.0)
    if params.physics.nlbpar and nmu > 1:
        v1 = np.where(active, x_list[1], 0.0)
        v1 = v1 - np.sum(q0 * v1, axis=1, keepdims=True) * q0
        n1 = np.linalg.norm(v1, axis=1, keepdims=True)
        q1 = np.where(n1 > 1e-14 * np.maximum(n0, 1.0), v1 / np.where(n1 > 0, n1, 1.0), 0.0)
        basis = np.stack((q0, q1), axis=2)
    else:
        basis = q0[:, :, None]
    rank = basis.shape[2]

    if paired:
        m = nvp // 2
        hi = slice(nvp - m, nvp)
        p0_raw = np.sqrt(2.0 * field_vp[hi] * env[hi])
        v_used = np.abs(vel[:, hi])
    else:
        hi = slice(None)
        p0_raw = np.sqrt(field_vp * env)
        v_used = vel
    norm_e = float(np.linalg.norm(p0_raw))
    p_e = p0_raw / norm_e

    ce = np.stack([np.sum(basis * x[:, :, None], axis=1) for x in x_list], axis=0) * norm_e
    re = np.stack([np.sum(basis * y[:, :, None], axis=1) for y in y_list], axis=0) * norm_e
    ce = np.where(active[None], ce, 0.0)
    re = np.where(active[None], re, 0.0)

    ke = min(len(x_list), nsp * rank)
    ce_f = np.moveaxis(ce.reshape(len(x_list), nsp * rank, ns, nx, ny), (0, 1), (-1, -2))
    re_f = np.moveaxis(re.reshape(len(x_list), nsp * rank, ns, nx, ny), (0, 1), (-1, -2))
    if ke == 1:
        u_vec = ce_f[..., 0]
        unorm = np.linalg.norm(u_vec, axis=-1, keepdims=True)
        lam_e = np.sum(ce_f[..., 0] * re_f[..., 0], axis=-1, keepdims=True)
        coef_e = np.where(unorm > 0, u_vec / np.where(unorm > 0, unorm, 1.0), 0.0)[..., None]
    else:
        m_e = ce_f @ np.swapaxes(re_f, -1, -2)
        m_e = 0.5 * (m_e + np.swapaxes(m_e, -1, -2))
        ev, vec = np.linalg.eigh(m_e)
        order = np.argsort(np.abs(ev), axis=-1)[..., -ke:]
        lam_e = np.take_along_axis(ev, order, axis=-1)
        coef_e = np.take_along_axis(vec, order[..., None, :], axis=-1)
    coef_e = np.moveaxis(coef_e.reshape(ns, nx, ny, nsp, rank, ke), (-1, -3, -2), (0, 1, 2))
    lam_e = np.moveaxis(lam_e, -1, 0)
    one_plus_e = 1.0 + lam_e

    if params.physics.nlapar:
        p1_raw = v_full[hi] * p0_raw
        norm_o = float(np.linalg.norm(p1_raw))
        p_o = p1_raw / norm_o
        pivot_o = int(np.argmax(np.abs(v_full * env)))
        root_o = np.sqrt(np.take(mass, pivot_o, axis=-5)).reshape(nsp, nmu, ns, 1, 1)
        scale_o = v_full[pivot_o] * np.sqrt(field_vp[pivot_o] * env[pivot_o])
        g2f_o = np.take(np.asarray(pre.fields.g2f_factor), pivot_o, axis=-5).reshape(
            nsp, nmu, ns, nx, ny
        )
        aw_o = np.take(np.asarray(pre.fields.apar_v_weight), [pivot_o], axis=1)
        aw_o = (aw_o * np.asarray(pre.fields.apar_gyro_weight)).reshape(nsp, nmu, ns, nx, ny)
        apar_diag = np.asarray(pre.fields.apar_diag).reshape(1, 1, ns, nx, ny)
        kperp_sq = np.asarray(pre.fields.kperp_sq).reshape(1, 1, ns, nx, ny)
        x_o = (g2f_o * root_o) / scale_o
        y_o = (aw_o / apar_diag) / (root_o * scale_o)
        co = np.where(active, np.sum(basis * x_o[:, :, None], axis=1) * norm_o, 0.0)
        ro = np.where(active, np.sum(basis * y_o[:, :, None], axis=1) * norm_o, 0.0)
        cnorm = np.sqrt(np.sum(co**2, axis=(0, 1), keepdims=True))
        coef_o = np.where(cnorm > 0, co / np.where(cnorm > 0, cnorm, 1.0), 0.0)[None]
        lam_o = np.sum(co * ro, axis=(0, 1))[None]
        # compute 1 + lam_o = k_perp^2 / apar_diag directly to avoid cancellation at high beta
        one_plus_o = np.where(active[0, 0], kperp_sq[0, 0] / apar_diag[0, 0], 1.0)[None]
    else:
        p_o = coef_o = lam_o = one_plus_o = None

    # global spectral bounds on the nonzero eigenvalues of C^(1/2) V C V C^(1/2)
    v2 = v_used**2
    v2_pe = np.sum(v2 * (p_e[None, :] ** 2), axis=1)
    se_a = np.sum(coef_e**2, axis=2)
    d2_ue = np.einsum("kasxy,a->ksxy", se_a, v2_pe)
    d2_max_e = float(np.max(v2)) + float(
        np.max(np.sum(np.maximum(lam_e, 0.0) * d2_ue, axis=0), initial=0.0)
    )
    if paired:
        c_max_o = 1.0 + float(np.max(lam_o, initial=0.0)) if lam_o is not None else 1.0
        b_hi = d2_max_e * max(1.0, c_max_o)
        inv_d2_max = float(np.max(1.0 / v2))
        if p_o is not None:
            assert coef_o is not None and lam_o is not None and one_plus_o is not None
            inv_d2_po = np.sum((1.0 / v2) * (p_o[None, :] ** 2), axis=1)
            so_a = np.sum(coef_o**2, axis=2)
            inv_d2_uo = np.einsum("kasxy,a->ksxy", so_a, inv_d2_po)
            inv_d2_o = inv_d2_max + float(
                np.max(np.sum(np.maximum(-lam_o / one_plus_o, 0.0) * inv_d2_uo, axis=0), initial=0.0)
            )
        else:
            inv_d2_o = inv_d2_max
        inv_c_min_e = 1.0 / min(1.0, float(np.min(one_plus_e, initial=1.0)))
        a_lo = 1.0 / (inv_d2_o * inv_c_min_e)
    else:
        c_max = max(
            1.0,
            1.0 + float(np.max(lam_e, initial=0.0)),
            1.0 + float(np.max(lam_o, initial=0.0)) if lam_o is not None else 1.0,
        )
        c_min = min(
            1.0,
            float(np.min(one_plus_e, initial=1.0)),
            float(np.min(one_plus_o, initial=1.0)) if one_plus_o is not None else 1.0,
        )
        b_hi = d2_max_e * c_max
        a_lo = float(np.min(v2[v2 > 0])) * (c_min**2)

    sigma, omega = _zolotarev_inv_sqrt(a_lo * 0.9, b_hi * 1.1)
    denom = v2[:, None, :] + sigma[None, :, None] ** 2
    d2_over = v2[:, None, :] / denom
    s2_over = (sigma[None, :, None] ** 2) / denom
    sd_over = (sigma[None, :, None] * v_used[:, None, :]) / denom

    upwind = {
        "coef_e": coef_e,
        "lam_e": lam_e,
        "one_plus_e": one_plus_e,
        "omega": omega,
        "phi_e_d2": d2_over * p_e[None, None, :],
        "phi_e_sd": sd_over * p_e[None, None, :],
        "ge_tab": np.sum(d2_over * (p_e[None, None, :] ** 2), axis=-1),
        "gbe_tab": np.sum(s2_over * (p_e[None, None, :] ** 2), axis=-1),
    }
    if not paired:
        upwind["xee_tab"] = np.sum(sd_over * (p_e[None, None, :] ** 2), axis=-1)
    if p_o is not None:
        upwind.update(
            coef_o=coef_o,
            lam_o=lam_o,
            one_plus_o=one_plus_o,
            phi_o_d2=d2_over * p_o[None, None, :],
            phi_o_sd=sd_over * p_o[None, None, :],
            go_tab=np.sum(d2_over * (p_o[None, None, :] ** 2), axis=-1),
            gbo_tab=np.sum(s2_over * (p_o[None, None, :] ** 2), axis=-1),
            xeo_tab=np.sum(sd_over * (p_e[None, None, :] * p_o[None, None, :]), axis=-1),
        )
        if not paired:
            upwind["geo_tab"] = np.sum(d2_over * (p_e[None, None, :] * p_o[None, None, :]), axis=-1)
            upwind["xoo_tab"] = np.sum(sd_over * (p_o[None, None, :] ** 2), axis=-1)
    return basis, UpwindFactors(paired=paired, **upwind)


def _solve_2x2(a00, a01, a10, a11, r0, r1, scale):
    inv_det = scale / (a00 * a11 - a01 * a10)
    return inv_det * (a11 * r0 - a01 * r1), inv_det * (-a10 * r0 + a00 * r1)


def _solve_3x3(mat, rhs, scale):
    m00, m01, m02 = mat[0, 0], mat[0, 1], mat[0, 2]
    m10, m11, m12 = mat[1, 0], mat[1, 1], mat[1, 2]
    m20, m21, m22 = mat[2, 0], mat[2, 1], mat[2, 2]
    c00 = m11 * m22 - m12 * m21
    c01 = m12 * m20 - m10 * m22
    c02 = m10 * m21 - m11 * m20
    c10 = m02 * m21 - m01 * m22
    c11 = m00 * m22 - m02 * m20
    c12 = m01 * m20 - m00 * m21
    c20 = m01 * m12 - m02 * m11
    c21 = m02 * m10 - m00 * m12
    c22 = m00 * m11 - m01 * m10
    inv_det = scale / (m00 * c00 + m01 * c01 + m02 * c02)
    r0, r1, r2 = rhs[0], rhs[1], rhs[2]
    return jnp.stack(
        (
            inv_det * (c00 * r0 + c10 * r1 + c20 * r2),
            inv_det * (c01 * r0 + c11 * r1 + c21 * r2),
            inv_det * (c02 * r0 + c12 * r1 + c22 * r2),
        ),
        axis=0,
    )


def _diagonal_block(lam, one_plus, g, gb):
    """Build I + diag(lam) G without cancellation when lam < 0."""
    idx = jnp.arange(len(lam))
    mat = lam[:, None, None] * g
    diag = jnp.where(
        lam[:, None] >= 0,
        1.0 + lam[:, None] * g[idx, idx],
        one_plus[:, None] - lam[:, None] * gb[idx, idx],
    )
    return mat.at[idx, idx].set(diag)


def _project_modes(coef, values):
    """Contract the small basis in order, leaving velocity and RHS columns."""
    nsp, nvp, rank = values.shape[:3]
    projected = coef[:, :, 0, None, None] * values[None, :, :, 0]
    for j in range(1, rank):
        projected = projected + coef[:, :, j, None, None] * values[None, :, :, j]
    return projected.reshape(coef.shape[0], nsp * nvp, -1)


def _lift_modes(coef, modes):
    """Lift the nonempty list of solved modes into the species basis."""
    lifted = coef[0, :, None, :, None] * modes[0][:, :, None]
    for j in range(1, len(modes)):
        lifted = lifted + coef[j, :, None, :, None] * modes[j][:, :, None]
    return lifted


def _zolotarev_paired(hl, hr, up):
    """Apply the matrix-free even/odd Zolotarev-Woodbury core to both incident differences."""
    nsp, nvp, rank, ns, nx, ny = hl.shape
    m = nvp // 2
    hi_l, lo_l = hl[:, nvp - m :], hl[:, :m][:, ::-1]
    hi_r, lo_r = hr[:, nvp - m :], hr[:, :m][:, ::-1]
    ye = jnp.stack(
        (hi_l.real + lo_l.real, hi_l.imag + lo_l.imag, hi_r.real + lo_r.real, hi_r.imag + lo_r.imag),
        axis=3,
    )
    yo = jnp.stack(
        (hi_l.real - lo_l.real, hi_l.imag - lo_l.imag, hi_r.real - lo_r.real, hi_r.imag - lo_r.imag),
        axis=3,
    )

    coef_e, lam_e, one_plus_e = up.coef_e, up.lam_e, up.one_plus_e
    omega = up.omega
    ke = coef_e.shape[0]
    coef_o = up.coef_o
    ko = coef_o.shape[0] if coef_o is not None else 0
    count = omega.shape[0]
    ncols = 4 * ns * nx * ny
    pe_d2 = up.phi_e_d2.transpose(1, 0, 2).reshape(count, nsp * m)
    pe_sd = up.phi_e_sd.transpose(1, 0, 2).reshape(count, nsp * m)
    ge_tab, gbe_tab = up.ge_tab, up.gbe_tab

    if ke == 1 and ko == 0:
        ce0 = coef_e[0, :, 0]
        ye_s = (ce0[:, None, None] * ye[:, :, 0]).reshape(nsp * m, ncols)
        yo_s = (ce0[:, None, None] * yo[:, :, 0]).reshape(nsp * m, ncols)
        ze = (pe_d2 @ ye_s).reshape(count, 4, ns, nx, ny)
        zo = (pe_sd @ yo_s).reshape(count, 4, ns, nx, ny)
        g_e = (ge_tab.T @ (ce0**2).reshape(nsp, ns * nx * ny)).reshape(count, ns, nx, ny)
        inv_den = (omega[:, None, None, None] * lam_e[0][None]) / (1.0 + lam_e[0][None] * g_e)
        oe = (pe_d2.T @ ((-inv_den[:, None]) * ze).reshape(count, ncols)).reshape(
            nsp, m, 4, ns, nx, ny
        )
        oo = (pe_sd.T @ (inv_den[:, None] * zo).reshape(count, ncols)).reshape(
            nsp, m, 4, ns, nx, ny
        )
        out_e = (ce0[:, None, None] * oe)[:, :, None]
        out_o = (ce0[:, None, None] * oo)[:, :, None]
    else:
        ye_ke = _project_modes(coef_e, ye)
        yo_ke = _project_modes(coef_e, yo)
        ze_e = [(pe_d2 @ ye_ke[j]).reshape(count, 4, ns, nx, ny) for j in range(ke)]
        ze_o = [(pe_sd @ yo_ke[j]).reshape(count, 4, ns, nx, ny) for j in range(ke)]
        see = jnp.sum(coef_e[:, None] * coef_e[None, :], axis=3)
        ge = jnp.einsum("ijasxy,ak->ijksxy", see, ge_tab)
        gbe = jnp.einsum("ijasxy,ak->ijksxy", see, gbe_tab)
        ae = _diagonal_block(lam_e, one_plus_e, ge, gbe)
        w4 = omega[:, None, None, None, None]

        if coef_o is None:
            se0, se1 = _solve_2x2(
                ae[0, 0, :, None],
                ae[0, 1, :, None],
                ae[1, 0, :, None],
                ae[1, 1, :, None],
                lam_e[0, None, None] * ze_e[0],
                lam_e[1, None, None] * ze_e[1],
                -w4,
            )
            so0, so1 = _solve_2x2(
                ae[0, 0, :, None],
                ae[0, 1, :, None],
                ae[1, 0, :, None],
                ae[1, 1, :, None],
                lam_e[0, None, None] * ze_o[0],
                lam_e[1, None, None] * ze_o[1],
                w4,
            )
            se_sp = [(pe_d2.T @ s.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for s in (se0, se1)]
            so_sp = [(pe_sd.T @ s.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for s in (so0, so1)]
            out_e = _lift_modes(coef_e, se_sp)
            out_o = _lift_modes(coef_e, so_sp)
        else:
            lam_o, one_plus_o = up.lam_o, up.one_plus_o
            po_d2 = up.phi_o_d2.transpose(1, 0, 2).reshape(count, nsp * m)
            po_sd = up.phi_o_sd.transpose(1, 0, 2).reshape(count, nsp * m)
            ye_ko = _project_modes(coef_o, ye)
            yo_ko = _project_modes(coef_o, yo)
            zo_e = [(po_sd @ ye_ko[j]).reshape(count, 4, ns, nx, ny) for j in range(ko)]
            zo_o = [(po_d2 @ yo_ko[j]).reshape(count, 4, ns, nx, ny) for j in range(ko)]
            soo = jnp.sum(coef_o[:, None] * coef_o[None, :], axis=3)
            go = jnp.einsum("ijasxy,ak->ijksxy", soo, up.go_tab)
            gbo = jnp.einsum("ijasxy,ak->ijksxy", soo, up.gbo_tab)
            ao = _diagonal_block(lam_o, one_plus_o, go, gbo)
            seo = jnp.sum(coef_e[:, None] * coef_o[None, :], axis=3)
            xp = jnp.einsum("ijasxy,ak->ijksxy", seo, up.xeo_tab)

            if ke == 1 and ko == 1:
                ae00, ao00, xp00 = ae[0, 0, :, None], ao[0, 0, :, None], xp[0, 0, :, None]
                le0, lo0 = lam_e[0, None, None], lam_o[0, None, None]
                se_e, se_o = _solve_2x2(
                    ae00, le0 * xp00, -lo0 * xp00, ao00, le0 * ze_e[0], -lo0 * zo_e[0], -w4
                )
                so_o, so_e = _solve_2x2(
                    ao00, lo0 * xp00, -le0 * xp00, ae00, lo0 * zo_o[0], -le0 * ze_o[0], -w4
                )
                te = (pe_d2.T @ se_e.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny)
                to_e = (po_sd.T @ se_o.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny)
                to = (po_d2.T @ so_o.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny)
                te_o = (pe_sd.T @ so_e.reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny)
                out_e = _lift_modes(coef_e, [te]) + _lift_modes(coef_o, [to_e])
                out_o = _lift_modes(coef_o, [to]) + _lift_modes(coef_e, [te_o])
            else:
                top_e = jnp.concatenate((ae, lam_e[:, None, None] * xp), axis=1)
                bot_e = jnp.concatenate((-lam_o[:, None, None] * jnp.swapaxes(xp, 0, 1), ao), axis=1)
                me = jnp.concatenate((top_e, bot_e), axis=0)[:, :, :, None]
                rhs_e = jnp.stack(
                    (lam_e[0, None, None] * ze_e[0], lam_e[1, None, None] * ze_e[1], -lam_o[0, None, None] * zo_e[0]),
                    axis=0,
                )
                sol_e = _solve_3x3(me, rhs_e, -w4)

                top_o = jnp.concatenate((ao, lam_o[:, None, None] * jnp.swapaxes(xp, 0, 1)), axis=1)
                bot_o = jnp.concatenate((-lam_e[:, None, None] * xp, ae), axis=1)
                mo = jnp.concatenate((top_o, bot_o), axis=0)[:, :, :, None]
                rhs_o = jnp.stack(
                    (lam_o[0, None, None] * zo_o[0], -lam_e[0, None, None] * ze_o[0], -lam_e[1, None, None] * ze_o[1]),
                    axis=0,
                )
                sol_o = _solve_3x3(mo, rhs_o, -w4)

                se_sp = [(pe_d2.T @ sol_e[j].reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for j in range(ke)]
                soe_sp = [(po_sd.T @ sol_e[ke + j].reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for j in range(ko)]
                so_sp = [(po_d2.T @ sol_o[j].reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for j in range(ko)]
                seo_sp = [(pe_sd.T @ sol_o[ko + j].reshape(count, ncols)).reshape(nsp, m, 4, ns, nx, ny) for j in range(ke)]
                out_e = _lift_modes(coef_e, se_sp) + _lift_modes(coef_o, soe_sp)
                out_o = _lift_modes(coef_o, so_sp) + _lift_modes(coef_e, seo_sp)

    oe, oo = 0.5 * out_e, 0.5 * out_o
    centre = jnp.zeros((nsp, nvp - 2 * m, rank, 4, ns, nx, ny), dtype=oe.dtype)
    comb = jnp.concatenate(((oe - oo)[:, ::-1], centre, oe + oo), axis=1)
    return jax.lax.complex(comb[:, :, :, 0], comb[:, :, :, 1]), jax.lax.complex(
        comb[:, :, :, 2], comb[:, :, :, 3]
    )


def _zolotarev_general(hl, hr, up):
    """Apply the matrix-free Zolotarev-Woodbury core on an unpaired velocity grid."""
    nsp, nvp, _, ns, nx, ny = hl.shape
    y = jnp.stack((hl.real, hl.imag, hr.real, hr.imag), axis=3)
    coef_e, lam_e, one_plus_e = up.coef_e, up.lam_e, up.one_plus_e
    omega = up.omega
    ke = coef_e.shape[0]
    coef_o = up.coef_o
    ko = coef_o.shape[0] if coef_o is not None else 0
    count = omega.shape[0]
    ncols = 4 * ns * nx * ny
    pe_d2 = up.phi_e_d2.transpose(1, 0, 2).reshape(count, nsp * nvp)
    pe_sd = up.phi_e_sd.transpose(1, 0, 2).reshape(count, nsp * nvp)

    y_ke = _project_modes(coef_e, y)
    z1_list = [(pe_d2 @ y_ke[j]).reshape(count, 4, ns, nx, ny) for j in range(ke)]
    z2_list = [(pe_sd @ y_ke[j]).reshape(count, 4, ns, nx, ny) for j in range(ke)]
    see = jnp.sum(coef_e[:, None] * coef_e[None, :], axis=3)
    ge = jnp.einsum("ijasxy,ak->ijksxy", see, up.ge_tab)
    gbe = jnp.einsum("ijasxy,ak->ijksxy", see, up.gbe_tab)
    xee = jnp.einsum("ijasxy,ak->ijksxy", see, up.xee_tab)

    odd_basis = None
    if coef_o is not None:
        lam_o, one_plus_o = up.lam_o, up.one_plus_o
        po_d2 = up.phi_o_d2.transpose(1, 0, 2).reshape(count, nsp * nvp)
        po_sd = up.phi_o_sd.transpose(1, 0, 2).reshape(count, nsp * nvp)
        odd_basis = coef_o, po_d2, po_sd
        y_ko = _project_modes(coef_o, y)
        z1_list += [(po_d2 @ y_ko[j]).reshape(count, 4, ns, nx, ny) for j in range(ko)]
        z2_list += [(po_sd @ y_ko[j]).reshape(count, 4, ns, nx, ny) for j in range(ko)]
        soo = jnp.sum(coef_o[:, None] * coef_o[None, :], axis=3)
        seo = jnp.sum(coef_e[:, None] * coef_o[None, :], axis=3)
        go = jnp.einsum("ijasxy,ak->ijksxy", soo, up.go_tab)
        gbo = jnp.einsum("ijasxy,ak->ijksxy", soo, up.gbo_tab)
        geo = jnp.einsum("ijasxy,ak->ijksxy", seo, up.geo_tab)
        xeo = jnp.einsum("ijasxy,ak->ijksxy", seo, up.xeo_tab)
        xoo = jnp.einsum("ijasxy,ak->ijksxy", soo, up.xoo_tab)
        g = jnp.concatenate(
            (jnp.concatenate((ge, geo), axis=1), jnp.concatenate((jnp.swapaxes(geo, 0, 1), go), axis=1)),
            axis=0,
        )
        gb = jnp.concatenate(
            (
                jnp.concatenate((gbe, -geo), axis=1),
                jnp.concatenate((-jnp.swapaxes(geo, 0, 1), gbo), axis=1),
            ),
            axis=0,
        )
        xp = jnp.concatenate(
            (jnp.concatenate((xee, xeo), axis=1), jnp.concatenate((jnp.swapaxes(xeo, 0, 1), xoo), axis=1)),
            axis=0,
        )
        lam = jnp.concatenate((lam_e, lam_o), axis=0)
        one_plus = jnp.concatenate((one_plus_e, one_plus_o), axis=0)
    else:
        g, gb, xp, lam, one_plus = ge, gbe, xee, lam_e, one_plus_e

    a_blk = _diagonal_block(lam, one_plus, g, gb)
    top = jnp.concatenate((a_blk, lam[:, None, None] * xp), axis=1)
    bot = jnp.concatenate((-lam[:, None, None] * jnp.swapaxes(xp, 0, 1), a_blk), axis=1)
    mat = jnp.moveaxis(jnp.concatenate((top, bot), axis=0), (0, 1), (-2, -1))
    z1 = jnp.stack(z1_list, axis=0)
    z2 = jnp.stack(z2_list, axis=0)
    rhs = jnp.concatenate((lam[:, None, None] * z1, -lam[:, None, None] * z2), axis=0)
    rhs = jnp.moveaxis(rhs, (0, 2), (-2, -1))
    sol = -omega[:, None, None, None, None, None] * jnp.linalg.solve(mat, rhs)
    sol = jnp.moveaxis(sol, (-2, -1), (0, 2))
    k_tot = ke + ko
    s1, s2 = sol[:k_tot], sol[k_tot:]
    out = _lift_modes(
        coef_e,
        [(pe_d2.T @ s1[j].reshape(count, ncols) + pe_sd.T @ s2[j].reshape(count, ncols)).reshape(nsp, nvp, 4, ns, nx, ny) for j in range(ke)],
    )
    if odd_basis is not None:
        coef_o, po_d2, po_sd = odd_basis
        out = out + _lift_modes(
            coef_o,
            [(po_d2.T @ s1[ke + j].reshape(count, ncols) + po_sd.T @ s2[ke + j].reshape(count, ncols)).reshape(nsp, nvp, 4, ns, nx, ny) for j in range(ko)],
        )
    return jax.lax.complex(out[:, :, :, 0], out[:, :, :, 1]), jax.lax.complex(
        out[:, :, :, 2], out[:, :, :, 3]
    )


def _upwind_planes(up, plane):
    """Transform the Fourier-dependent factors, leaving velocity tables whole."""
    return {
        "coef_e": plane(up.coef_e),
        "lam_e": plane(up.lam_e),
        "one_plus_e": plane(up.one_plus_e),
        "coef_o": plane(up.coef_o),
        "lam_o": plane(up.lam_o),
        "one_plus_o": plane(up.one_plus_o),
    }


def _solve_upwind_modes(solve, hl, hr, up, mesh):
    """Exchange the projected modes before expanding the velocity solve over poles."""

    def ky(x):
        return None if x is None else PartitionSpec(*([None] * (x.ndim - 1)), ("mu", "sp"))

    # reduce mu into ky tiles, then exchange species for independent ky solves
    projected = NamedSharding(mesh, PartitionSpec("sp", None, None, None, None, "mu"))
    whole = jax.tree.map(lambda _: PartitionSpec(), up)
    factors = replace(whole, **_upwind_planes(up, ky))
    local = jax.shard_map(
        solve,
        mesh=mesh,
        in_specs=(ky(hl), ky(hr), factors),
        out_specs=(ky(hl), ky(hr)),
        check_vma=False,
    )
    hl, hr = jax.lax.with_sharding_constraint((hl, hr), projected)
    return jax.lax.with_sharding_constraint(local(hl, hr, up), projected)


def _upwind_flux(d, sbp, mesh):
    """Average the two central cells' absolute forms on each third difference."""
    adi = d.ndim == 5
    d6 = d[None] if adi else d
    minus, plus = sbp.minus, sbp.plus
    basis = sbp.volume_basis
    rank = basis.shape[2]
    # shift the compact per-species mu basis forward instead of shifting the full 6D difference
    basis_next = _forward(basis, plus)

    def project(b):
        if rank == 1:
            b0 = b[:, None, :, 0]
            return jax.lax.complex(
                jnp.sum(b0 * d6.real, axis=2, keepdims=True),
                jnp.sum(b0 * d6.imag, axis=2, keepdims=True),
            )
        b_exp = b[:, None]
        return jax.lax.complex(
            jnp.sum(b_exp * d6.real[:, :, :, None], axis=2),
            jnp.sum(b_exp * d6.imag[:, :, :, None], axis=2),
        )

    hl = project(basis)
    hr = _backward(project(basis_next), minus)

    up = sbp.volume_upwind
    solve = _zolotarev_paired if up.paired else _zolotarev_general
    # a second velocity transpose would replicate the projections across devices
    if (
        mesh is not None
        and mesh.shape["mu"] > 1
        and mesh.shape["vp"] == 1
        and hl.shape[-1] % mesh.size == 0
    ):
        ol, or_ = _solve_upwind_modes(solve, hl, hr, up, mesh)
    else:
        ol, or_ = solve(hl, hr, up)

    on = _forward(or_, plus)
    valid = _complete_windows(d6.shape[-3], sbp)
    ol = jnp.where(valid, ol, 0.0)
    on = jnp.where(valid, on, 0.0)

    vel = jnp.abs(sbp.velocity[None] if adi else sbp.velocity)
    if rank == 1:
        q0, q1 = basis[:, None, :, 0], basis_next[:, None, :, 0]
        ol0, on0 = ol[:, :, 0:1], on[:, :, 0:1]
        flux = jax.lax.complex(
            vel * d6.real + 0.5 * (q0 * ol0.real + q1 * on0.real),
            vel * d6.imag + 0.5 * (q0 * ol0.imag + q1 * on0.imag),
        )
    else:
        corr_r = sum(
            basis[:, None, :, j] * ol[:, :, j : j + 1].real
            + basis_next[:, None, :, j] * on[:, :, j : j + 1].real
            for j in range(rank)
        )
        corr_i = sum(
            basis[:, None, :, j] * ol[:, :, j : j + 1].imag
            + basis_next[:, None, :, j] * on[:, :, j : j + 1].imag
            for j in range(rank)
        )
        flux = jax.lax.complex(vel * d6.real + 0.5 * corr_r, vel * d6.imag + 0.5 * corr_i)
    return flux[0] if adi else flux


def _upwind_rate(x, sbp, mesh):
    """Unit-strength characteristic upwind contribution to dg/dt for x = A h."""
    flux = _upwind_flux(_third(x, sbp), sbp, mesh)
    return -sbp.face_scale * _third_transpose(flux, sbp, masked=True) / 64


def _kinetic_metric(geometry, params, fmax):
    def species(x):
        return np.asarray(x).reshape(() if params.physics.adiabatic_electrons else (-1, 1, 1, 1, 1, 1))

    vp = np.asarray(geometry["intvp"]).reshape(-1, 1, 1, 1, 1)
    mu = np.asarray(geometry["intmu"]).reshape(-1, 1, 1, 1)
    ffun = np.abs(geometry["ffun"]).reshape(-1, 1, 1)
    mass = species(params.physics.de) * species(params.physics.tmp) * vp * mu / (ffun * fmax)
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("SBP requires positive finite kinetic quadrature")
    return mass, species(params.physics.signz) * fmax / species(params.physics.tmp)


def _field_diagonal(pre, params):
    fields = pre.fields
    if params.physics.adiabatic_electrons:
        return (
            fields.phi_de_e / fields.phi_tmp_e
            + fields.phi_signz**2 * fields.phi_de * (1 - fields.phi_gamma) / fields.phi_tmp
        )
    return -fields.phi_diag


def _mode_response(pre, params, mass, fz):
    """Prepare local field maps on arbitrary s samples, accessed one Fourier mode at a time."""
    shape = np.broadcast_shapes(mass.shape, pre.species.bessel.shape)
    ns, nx, ny = shape[-3:]
    # Form the full velocity vectors only for the current mode, even at setup.
    root = np.sqrt(np.asarray(mass)).reshape(-1, ns).T[..., None]
    fz = np.asarray(fz)[..., 0, 0]
    vp = np.asarray(pre.fields.field_vp)[..., 0, 0]
    gyro = [np.asarray(pre.species.bessel)]
    weights = [np.asarray(pre.fields.phi_mu_weight)]
    ell = np.asarray(_field_diagonal(pre, params)).reshape(ns, nx, ny)
    if params.physics.nlbpar:
        gyro.append(np.asarray(pre.fields.bpar_chi_factor))
        weights.append(np.asarray(pre.fields.bpar_mu_weight))
    magnetic = None
    if params.physics.nlapar:
        magnetic = (
            np.asarray(pre.fields.g2f_factor),
            np.asarray(pre.fields.apar_v_weight) * np.asarray(pre.fields.apar_gyro_weight),
            np.asarray(pre.fields.apar_diag),
        )

    def mode(ix, iy):
        X = np.stack([(fz * j[..., ix, iy]).reshape(-1, ns).T for j in gyro], axis=-1)
        rows = [w[..., ix, iy] / ell[:, ix, iy] for w in weights]
        Y = np.stack([(vp * row).reshape(-1, ns).T for row in rows], axis=1)
        mu_rows = np.stack([row.reshape(-1, ns).T for row in rows], axis=1)
        skin_col = current_row = None
        if magnetic is not None:
            skin, current, diag = magnetic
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


def _endpoint_response(geometry, params, cell_pre: GKPre, trace):
    """Build the local g -> h field map at the physical endpoints."""
    if "face_bn" in geometry:
        samples = {k: geometry["face_" + k] for k in ("bn", "ffun", "little_g")}
    else:
        samples = _sampled_face_geometry(geometry, trace)
    face = {**geometry, **samples}
    for key in ("de", "mas", "signz", "tmp", "vthrat"):
        face[key] = jnp.atleast_1d(getattr(params.physics, key))
    bessel, b = _species_bessel_and_b(face)
    vp = face["vpgr"].reshape(-1, 1, 1, 1, 1)
    mu = face["mugr"].reshape(-1, 1, 1, 1)
    bn = face["bn"].reshape(-1, 1, 1)
    de = face["de"].reshape(-1, 1, 1, 1, 1, 1)
    fmax = maxwellian(de, params.numerics.dgrid, vp**2, bn, mu)
    # The parallel quadrature (including its field mask) is identical on faces.
    even_face = {**face, "intvp": jnp.ones(1)}
    if params.physics.adiabatic_electrons:
        bessel, fmax = bessel[0], fmax[0]
        fields = cell_pre.fields
        kwargs = dict(
            phi_tmp=fields.phi_tmp,
            phi_de=fields.phi_de,
            phi_tmp_e=fields.phi_tmp_e,
            phi_de_e=fields.phi_de_e,
            phi_signz=fields.phi_signz,
            phi_gamma=i0e(b[0]),
        )
        kwargs["phi_mu_weight"] = _adiabatic_charge_weight(
            params.physics.signz,
            params.physics.de,
            face["intmu"].reshape(-1, 1, 1, 1),
            even_face["intvp"].reshape(-1, 1, 1, 1, 1),
            bessel,
            bn,
        )
    elif params.physics.nlbpar:
        kwargs = precompute_bpar(even_face, params, bessel)
        kwargs["phi_mu_weight"] = kwargs.pop("phi_weight")
        kwargs["bpar_mu_weight"] = kwargs.pop("bpar_weight")
    else:
        weight, diag = _kinetic_phi_weights(even_face, bessel, b)
        kwargs = {"phi_mu_weight": weight, "phi_diag": diag}
    if params.physics.nlapar:
        kwargs.update(apar_response(face, params, bessel, fmax))
    pre = replace(
        cell_pre,
        fields=FieldCoefficients(field_vp=cell_pre.fields.field_vp, **kwargs),
        species=replace(cell_pre.species, bessel=bessel),
    )
    return _mode_response(pre, params, *_kinetic_metric(face, params, fmax))


def _field_data(geometry, pre, params, sbp, paired):
    """Build volume Woodbury solves and characteristic penalties at true open ends."""
    mass, fz = sbp.mass, sbp.maxwell
    shape = np.broadcast_shapes(mass.shape, pre.species.bessel.shape)
    ns, nx, ny = shape[-3:]
    nvp, nmu = shape[-5:-3]
    velocity = np.asarray(sbp.velocity).reshape(-1, nvp)
    cells = _mode_response(pre, params, mass, fz)
    average = zonal_lift = surface_diag = inv_ell = None
    if params.physics.adiabatic_electrons:
        inv_ell = np.asarray(1 / _field_diagonal(pre, params)).reshape(ns, nx, ny)
        surface_diag = np.asarray(
            pre.fields.phi_tmp_e / pre.fields.phi_de_e - jnp.sum(pre.fields.phi_corr_weight, axis=2)
        ).reshape(nx, ny)
        average = np.asarray(pre.geom_tensors.zonal_weights).reshape(ns)
        zonal_lift = np.zeros((ns, nx, ny))

    rows = np.zeros((1 + int(params.physics.nlbpar), velocity.shape[0] * nmu, ns, nx, ny))
    geometry_ky = np.asarray(pre.grid.ky_b).ravel()
    for ix, iy in np.ndindex(nx, ny):
        if not sbp.active[ix, iy]:
            continue
        matrix, mu_rows, c, r = cells(ix, iy)
        _validate_cells(c, r)
        rows[..., ix, iy] = np.moveaxis(np.linalg.solve(matrix, mu_rows), 0, -1)
        if surface_diag is not None and abs(geometry_ky[iy]) < 1e-10:
            assert inv_ell is not None and average is not None and zonal_lift is not None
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
            zonal_lift[:, ix, iy] = b / (surface + average @ (local - b))
    volume_basis = volume_upwind = None
    if sbp.damping is SBPDamping.UPWIND:
        volume_basis, volume_upwind = _upwind_factors(geometry, pre, params, sbp, paired)
    open_faces = (np.stack((sbp.minus, sbp.plus)) < 0) & sbp.active
    faces = np.argwhere(open_faces).astype(np.int32)
    endpoints = _endpoint_response(geometry, params, pre, sbp.trace) if len(faces) else None
    basis, correction = _face_factors(faces, endpoints, velocity, nmu, paired)
    face_slot = np.full((2, nx, ny), -1, dtype=np.int32)
    face_slot[tuple(faces.T)] = np.arange(len(faces))
    return replace(
        sbp,
        average=average[:, None, None] if average is not None else None,
        zonal_lift=zonal_lift,
        volume_basis=volume_basis,
        volume_upwind=volume_upwind,
        face_even_odd=correction if paired else None,
        face_correction=None if paired else correction,
        inverse_rows=rows.reshape((len(rows),) + pre.fields.phi_mu_weight.shape),
        faces=faces,
        face_slot=face_slot,
        mu_basis=basis,
    )


def _paired_velocity(geometry):
    """Whether the parallel velocity nodes and weights are reflection symmetric."""
    w = np.asarray(geometry["intvp"])
    v = np.asarray(geometry["vpgr"])
    tolerance = 8 * np.finfo(float).eps * np.max(abs(v))
    return np.array_equal(w, w[::-1]) and np.allclose(v, -v[::-1], atol=tolerance, rtol=0)


def precompute_sbp_parallel(geometry, params, pre: GKPre) -> SBPCoefficients[jax.Array]:
    """Concrete, one-time metric validation and face eigensolves before time stepping."""
    ns = len(geometry["ints"])
    paired = _paired_velocity(geometry)
    ds = pre.grid.sgr_dist
    parallel = params.numerics.parallel
    norm = ds * block_weights(ns)
    minus, plus = (np.asarray(geometry[key]) for key in ("ixminus", "ixplus"))
    ix, iy = np.indices(plus.shape)
    for link, reverse in ((plus, minus), (minus, plus)):
        valid = link >= 0
        if np.any(link[valid] >= len(link)) or np.any(reverse[link[valid], iy[valid]] != ix[valid]):
            raise ValueError("SBP requires reciprocal parallel links")
    active = (pre.grid.kx_b.reshape(-1, 1) != 0) | (np.abs(pre.grid.ky_b.reshape(-1)) >= 1e-10)
    mass, fz = _kinetic_metric(geometry, params, pre.species.fmaxwl)
    if not np.isfinite(ds) or ds <= 0:
        raise ValueError("SBP requires positive finite parallel spacing")
    speed = np.asarray(pre.species.upar)
    scale = np.max(abs(speed), axis=tuple(range(speed.ndim - 3)), keepdims=True)
    if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError("SBP requires a positive streaming scale")
    velocity = speed[..., :1, :, :] / scale[..., :1, :, :]
    if not np.allclose(speed, scale * velocity, rtol=2e-13, atol=0):
        raise ValueError("SBP requires a separable streaming speed of fixed orientation")
    if not np.isfinite(params.numerics.disp_par) or params.numerics.disp_par < 0:
        raise ValueError("SBP damping requires nonnegative disp_par")

    stencil = _parallel_stencil(parallel.closure, norm, minus, plus)
    sbp: SBPCoefficients[np.ndarray] = SBPCoefficients(
        **vars(stencil),
        damping=parallel.damping,
        active=np.asarray(active),
        mass=mass,
        maxwell=fz,
        velocity=velocity,
        amplitude=np.sqrt(mass * scale),
    )
    sbp = _field_data(geometry, pre, params, sbp, paired)
    if plus.shape[1] > 1:
        # pad only the indices for the fixed-width cfl map.
        assert sbp.faces is not None
        face_ky = sbp.faces[:, 2]
        by_ky = [np.flatnonzero(face_ky == iy) for iy in range(plus.shape[1])]
        slots = np.full((len(by_ky), max(map(len, by_ky))), -1, dtype=np.int32)
        for iy, indices in enumerate(by_ky):
            slots[iy, : len(indices)] = indices
        sbp = replace(sbp, ky_face_indices=slots)
    device = jax.tree.map(jnp.asarray, sbp)
    # only pair nodes within a shard for volume moments
    pair_moments = paired and params.execution.n_gpus_vp == 1
    device = _volume_factors(geometry, params, pre, device, pair_moments)
    if params.physics.nlapar:
        # A_parallel is constant in velocity, so M(g + K A) = M(g) + M(K) A.
        q, t, speed_q = sbp_moments(pre.fields.g2f_factor, replace(pre, sbp=device))
        device = replace(device, skin_q=q, skin_t=t, skin_speed_q=speed_q)
    return device


def slice_sbp_ky(sbp: SBPCoefficients[jax.Array], iky) -> SBPCoefficients[jax.Array]:
    """Restrict the precomputed operator and its physical face penalties to one ky."""

    def plane(x):
        return None if x is None else jax.lax.dynamic_slice_in_dim(x, iky, 1, axis=-1)

    origin = sbp.origin
    if origin is not None:
        origin = replace(origin, iy=0, present=origin.iy == iky)
    minus, plus = plane(sbp.minus), plane(sbp.plus)
    pairs = link_slot = None
    if sbp.link_matrix is not None:
        assert minus is not None and plus is not None
        # local kx slots with masked open ends
        ix = jnp.arange(len(minus), dtype=jnp.int32)
        pairs = jnp.stack((ix, jnp.maximum(minus[:, 0], 0), jnp.zeros_like(ix)))
        link_slot = jnp.stack((jnp.where(minus >= 0, ix[:, None], -1), plus))
    up = sbp.volume_upwind
    if sbp.damping is SBPDamping.UPWIND:
        assert up is not None
        up = replace(up, **_upwind_planes(up, plane))
    assert sbp.ky_face_indices is not None and sbp.faces is not None
    slots = sbp.ky_face_indices[iky]
    indices = jnp.maximum(slots, 0)
    face_slot = plane(sbp.face_slot)
    if slots.shape[0]:
        assert face_slot is not None
        # the local slot map excludes padding
        match = (face_slot[..., None] == slots) & (slots >= 0)
        face_slot = jnp.where(jnp.any(match, -1), jnp.argmax(match, -1), -1).astype(jnp.int32)

    def faces(x):
        return None if x is None else x[indices]

    return replace(
        sbp,
        origin=origin,
        minus=minus,
        plus=plus,
        active=plane(sbp.active),
        inverse_rows=plane(sbp.inverse_rows),
        stream_gradient=plane(sbp.stream_gradient),
        z_response=plane(sbp.z_response),
        zonal_lift=plane(sbp.zonal_lift),
        volume_basis=plane(sbp.volume_basis),
        volume_upwind=up,
        skin_q=plane(sbp.skin_q),
        skin_t=plane(sbp.skin_t),
        skin_speed_q=plane(sbp.skin_speed_q),
        link_pairs=pairs,
        link_slot=link_slot,
        ky_face_indices=None,
        faces=sbp.faces[indices].at[:, 2].set(0),
        mu_basis=faces(sbp.mu_basis),
        face_correction=faces(sbp.face_correction),
        face_even_odd=faces(sbp.face_even_odd),
        face_slot=face_slot,
    )


def _gyro_field(phi, bpar, pre):
    psi = pre.species.bessel * phi
    if bpar is not None:
        psi = psi + pre.fields.bpar_chi_factor * bpar
    return psi


def _velocity_window(x, n_vp=1):
    """Five parallel-velocity neighbours with zero exterior samples."""
    if n_vp > 1:
        ext = sharding.halo(x, x.ndim - 5, "vp", n_vp)
    else:
        pad = [(0, 0)] * x.ndim
        pad[-5] = (2, 2)
        ext = jnp.pad(x, pad)
    return tuple(jax.lax.slice_in_dim(ext, i, i + x.shape[-5], axis=-5) for i in range(5))


def _volume_factors(geometry, params, pre, sbp, paired):
    """Separate v from the Fourier grid in the skew, adjoint and damping coefficients."""
    fz = sbp.maxwell
    metric = sbp.mass * sbp.norm
    trap = pre.species.utrap / pre.grid.dvp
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
    skew_lift = sum(c * x for c, x in zip(skew, window)) - 0.5 * lf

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
    stream_gradient = _derivative(f0, sbp)
    stream_v = -pre.species.upar * envelope
    # Z^T W (f + F psi) uses one v sum of f and this precontracted response.
    z_response = (
        jnp.sum(metric * fz * stream_v, axis=-5, keepdims=True) * stream_gradient
        - jnp.sum(metric * fz * lf, axis=-5, keepdims=True)
    )
    # A shared profile sees only the presence of a link on its side of the block.
    # Preserve the full contraction on asymmetric imported velocity grids.
    half = (len(v) + 1) // 2

    def adjoint_weight(link):
        links = np.full((1, 1), link, dtype=np.int32)
        block = replace(sbp, minus=links, plus=links)
        if sbp.link_matrix is not None:
            pairs, slots = _link_indices(links)
            block = replace(block, link_pairs=pairs, link_slot=slots)
        g = _derivative(f0, block)
        t = metric * (stream_v * g - lf)
        return t[..., half:, :, :, :, :] if paired else t

    inv_metric = 1 / metric
    vp_mass = np.asarray(geometry["intvp"]).reshape(v.shape) / envelope
    mass0 = factor(sbp.mass, vp_mass)
    sbp = replace(
        sbp,
        skew_lift=skew_lift,
        skew_taps=skew,
        stream_gradient=stream_gradient,
        stream_v=stream_v,
        z_response=z_response,
        paired_vp=pre.fields.field_vp[half:] if paired else None,
        t_open=adjoint_weight(-1),
        t_link=adjoint_weight(0),
        inv_metric=inv_metric,
        face_scale=sbp.amplitude * inv_metric,
        inv_mu=1 / (mass0 * sbp.norm),
        velocity_envelope=sbp.velocity * envelope,
    )

    # cancel sqrt(w_v / E_v) between the streaming amplitudes and the metric
    a = factor(sbp.amplitude, np.sqrt(vp_mass))
    sbp = _streaming_taps(sbp, a, f0)
    if sbp.damping is SBPDamping.UPWIND:
        return sbp
    speed_v = None
    speed = np.asarray(pre.species.abs_dum2_par)
    if abs(params.numerics.idisp) == 1:
        # Use the largest speed, including on grids with a zero node.
        far = int(np.argmax(abs(v.ravel())))
        speed0 = np.take(speed, [far], axis=-5) / abs(v[far])
        if not np.allclose(speed, speed0 * abs(v), rtol=2e-13, atol=0):
            raise ValueError("SBP requires a separable absolute damping speed")
        speed_v = jnp.asarray(abs(v))
    else:
        speed0 = factor(speed, np.ones_like(v))
    # Include the adjacent block's final/first row in the two-cell halo.
    # An open end removes both the exterior row and the boundary row.
    c = mass0 * speed0
    c = jnp.concatenate((c[..., -1:, :, :], c, c[..., :1, :, :]), axis=-3)
    return replace(sbp, curvature_rows=c, speed_v=speed_v)


def _streaming_taps(sbp, a, f0):
    """Align the sparse block rows with the four off-centre curvature taps."""
    columns = np.asarray(sbp.columns)
    offsets = columns - np.arange(columns.shape[1])
    outside_stencil = (abs(offsets) > 2) & (np.asarray(sbp.weights)[..., 0, 0] != 0)
    correction_row = jnp.asarray(
        np.arange(columns.shape[1]) + np.where(outside_stencil, offsets, 0).sum(axis=0), dtype=jnp.int32
    )
    masks = [offsets == k for k in (-2, -1, 1, 2)] + [outside_stencil]

    def gather(x):
        return jnp.moveaxis(x[..., columns, :, :], -4, 0)

    weights = sbp.weights.reshape((len(columns),) + (1,) * (a.ndim - 3) + a.shape[-3:])
    stream = a * sbp.inv_mu * weights * gather(a)
    return replace(
        sbp,
        correction_row=correction_row,
        sat_source=a * f0,
        sat_lift=a * sbp.inv_mu,
        field_taps=stream * gather(f0),
        stream_sum=jnp.sum(stream, axis=0),
        stream_taps=jnp.stack(
            [jnp.sum(stream * mask.reshape(weights.shape), axis=0) for mask in masks]
        ),
    )


def _surface(fields, sbp, *, transpose=False):
    """Apply U or U^T to even fields. Only adiabatic phi has a surface term."""
    if sbp.zonal_lift is None:
        return fields
    left, right = sbp.zonal_lift, sbp.average
    if transpose:
        left, right = right, left
    return fields + left * jnp.sum(right * fields, axis=-3, keepdims=True)


def _project(q, pre):
    """Apply U R to a v-integrated argument and gyroaverage the even fields."""
    sbp = pre.sbp
    fields = jnp.sum(sbp.inverse_rows * q, axis=tuple(range(1, q.ndim - 2)))
    return _project_lift(fields, pre)


def _project_lift(fields, pre):
    """Apply the surface correction and lift the projected fields."""
    fields = _surface(fields, pre.sbp)
    return _gyro_field(fields[0], fields[1] if len(fields) == 2 else None, pre)


def sbp_moments(df, pre: GKPre):
    """Contract the even field, odd adjoint and optional speed weights over velocity."""
    sbp = pre.sbp
    assert sbp is not None and sbp.t_link is not None and sbp.t_open is not None
    q = even_moment(df, pre)
    odd = df
    if sbp.paired_vp is not None:
        hi, lo = velocity_pairs(df)
        odd = hi - lo
    first = jnp.arange(df.shape[-3])[:, None, None] < df.shape[-3] // 2
    linked = jnp.where(first, sbp.minus, sbp.plus) >= 0
    weight = jnp.where(linked, sbp.t_link, sbp.t_open)
    t = parallel_moment(odd, weight)
    speed_q = even_moment(df, pre, sbp.speed_v) if sbp.speed_v is not None else None
    return q, t, speed_q


def skin_moments(moments, apar, sbp: SBPCoefficients[jax.Array]):
    """Moments of physical f = g + K A_parallel from those of the evolved g."""
    skin = (sbp.skin_q, sbp.skin_t, sbp.skin_speed_q)
    return tuple(None if m is None else m + k * apar for m, k in zip(moments, skin))


def _adjoint_response(t, psi, pre):
    """Velocity-independent part of the adjoint lift."""
    sbp = pre.sbp
    t = t + sbp.z_response * psi
    axes = tuple(range(t.ndim - 3))
    fields = [jnp.sum(pre.species.bessel * t, axis=axes)]
    if pre.fields.bpar_mu_weight is not None:
        fields.append(jnp.sum(pre.fields.bpar_chi_factor * t, axis=axes))
    return _adjoint_lift(jnp.stack(fields), sbp)


def _adjoint_lift(fields, sbp):
    """Apply the transposed surface correction and inverse rows."""
    dual = _surface(fields, sbp, transpose=True)
    return sum(row * u for row, u in zip(sbp.inverse_rows, dual))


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
    side, ix, iy = sbp.faces.T
    nface, nsp, nmu, _ = sbp.mu_basis.shape
    return planes[side, ix, iy].reshape(nface, nsp, -1, nmu)


def _face_correction(values, sbp):
    """Project traces onto the magnetic moment basis and apply the characteristic core."""
    reduced = jnp.einsum("fsmr,fsvm->fsvr", sbp.mu_basis, values)
    if sbp.face_even_odd is not None:
        return _even_odd_apply(sbp.face_even_odd, reduced)
    flat = reduced.reshape(len(values), -1)
    return jnp.einsum("fij,fj->fi", sbp.face_correction, flat).reshape(reduced.shape)


def _face_penalties(left, right, sbp):
    """Apply characteristic penalties in trace space and return one plane per side."""
    if sbp.faces.shape[0] == 0:
        return jnp.zeros_like(left), jnp.zeros_like(right)
    values = _face_values(left, right, sbp)
    side = sbp.faces[:, 0]
    normal = (2 * side - 1)[:, None, None, None]
    velocity = sbp.velocity.reshape(values.shape[1], -1, 1)
    penalties = jnp.maximum(normal * velocity, 0) * values
    basis = sbp.mu_basis
    if basis.shape[-1]:
        penalties += jnp.einsum("fsmr,fsvr->fsvm", basis, _face_correction(values, sbp))
    penalties = penalties.reshape((len(side),) + left.shape[:-2])
    slot = sbp.face_slot
    picked = jnp.moveaxis(penalties[jnp.maximum(slot, 0)], (1, 2), (-2, -1))
    open_face = (slot >= 0).reshape((2,) + (1,) * (left.ndim - 2) + slot.shape[1:])
    planes = jnp.where(open_face, picked, 0)
    return planes[0], planes[1]


def _neighbours(f, sbp):
    """Four off-centre samples along reciprocal links."""
    minus, plus = sbp.minus, sbp.plus
    left = _linked(f[..., -2:, :, :], minus)
    right = _linked(f[..., :2, :, :], plus)
    fm2 = jnp.concatenate((left, f[..., :-2, :, :]), axis=-3)
    fm1 = jnp.concatenate((left[..., 1:, :, :], f[..., :-1, :, :]), axis=-3)
    fp1 = jnp.concatenate((f[..., 1:, :, :], right[..., :1, :, :]), axis=-3)
    fp2 = jnp.concatenate((f[..., 2:, :, :], right), axis=-3)
    return fm2, fm1, fp1, fp2


def _curvature_taps(sbp):
    """Off-diagonal entries of -Delta^T C Delta with missing rows zeroed."""
    minus, plus = sbp.minus, sbp.plus
    c = sbp.curvature_rows
    rows = jnp.arange(c.shape[-3])[:, None, None]
    valid = ((rows >= 2) | (minus >= 0)) & ((rows < len(rows) - 2) | (plus >= 0))
    c = jnp.where(valid, c, 0)
    cm, cc, cp = c[..., :-2, :, :], c[..., 1:-1, :, :], c[..., 2:, :, :]
    return -cm, 2 * (cm + cc), 2 * (cc + cp), -cp


def _curvature_rate(f, sbp):
    taps = zip(_curvature_taps(sbp), _neighbours(f, sbp))
    return sum(c * (x - f) for c, x in taps) * sbp.inv_mu


def _streaming_traces(f, psi, sbp):
    """Trace the scaled energy variable from the physical distribution."""

    def sample(i):
        row = f[..., i, :, :]
        return sbp.amplitude[..., i, :, :] * (
            row + sbp.maxwell[..., i, :, :] * psi[..., i, :, :]
        )

    return _traces(sample, sbp.trace)


def _streaming_field(psi, sbp):
    return sum(c * psi[..., j, :, :] for c, j in zip(sbp.field_taps, sbp.columns))


def _spatial_taps(sbp, damping):
    """Combine the four common streaming and curvature coefficients."""
    d = damping * (sbp.speed_v if sbp.speed_v is not None else 1.0) * sbp.inv_mu
    return tuple(
        sbp.velocity * s + d * c for s, c in zip(sbp.stream_taps[:4], _curvature_taps(sbp))
    )


def _spatial_rate(f, psi, sbp, damping):
    """Combine the block streaming and linked damping stencils on physical f."""
    traces = _streaming_traces(f, psi, sbp)
    if sbp.link_matrix is not None:
        x = sbp.amplitude * (f + sbp.maxwell * psi)
        penalty = _lift(*_face_penalties(*traces, sbp), sbp.trace, f.shape[-3])
        faces = sbp.face_scale * (sbp.velocity * _link_correction(x, sbp) - penalty)
    else:
        jumps = _face_jumps(traces, sbp, streaming=True)
        faces = sbp.face_scale * _lift(*jumps, sbp.trace, f.shape[-3])
    field = _streaming_field(psi, sbp)
    v = sbp.velocity
    # Restore the row sum of streaming after writing both stencils in differences.
    rate = (v * sbp.stream_sum) * f
    for tap, neighbour in zip(_spatial_taps(sbp, damping), _neighbours(f, sbp)):
        rate += tap * (neighbour - f)
    rate += v * sbp.stream_taps[4] * (f[..., sbp.correction_row, :, :] - f)
    return rate + sbp.velocity_envelope * field + faces


def _velocity_rate(df, taps, diss, mesh):
    """Apply the skew stencil and D4 with one shared two-plane halo."""
    n_vp = mesh.shape["vp"] if mesh is not None else 1

    def apply(f, weights, damping):
        window = _velocity_window(f, n_vp)
        return sum((k + c * damping) * u for k, c, u in zip(weights, VPAR_D4, window))

    if n_vp == 1:
        return apply(df, taps, diss)
    axes = ("sp", "vp", "mu") if df.ndim == 6 else ("vp", "mu")
    return sharding.velocity_map(
        apply, mesh, (df, taps, diss), (axes, (None, *axes), axes), PartitionSpec(*axes)
    )


def sbp_parallel_rhs(df, phi, bpar, params, pre: GKPre, moments, *, mesh=None):
    """SBP transport, trapping and dissipation on physical stage f and its moments."""
    sbp = pre.sbp
    assert sbp is not None and sbp.face_scale is not None
    assert sbp.skew_taps is not None and sbp.skew_lift is not None
    assert sbp.stream_v is not None and sbp.stream_gradient is not None
    assert sbp.inv_metric is not None and pre.fields.field_vp is not None
    q, t, speed_q = moments
    psi = _gyro_field(phi, bpar, pre)
    if sbp.damping is SBPDamping.UPWIND:
        x = sbp.amplitude * (df + sbp.maxwell * psi)
        traces = _traces(lambda i: x[..., i, :, :], sbp.trace)
        penalty = _lift(*_face_penalties(*traces, sbp), sbp.trace, x.shape[-3])
        orbit = sbp.face_scale * (sbp.velocity * _derivative_numerator(x, sbp) - penalty)
        orbit += params.numerics.disp_par * _upwind_rate(x, sbp, mesh)
    else:
        orbit = _spatial_rate(df, psi, sbp, params.numerics.disp_par / 12)

    # Apply the skew stencil to f, folding its action on F psi into the lift.
    # D4 acts on f alone and uses the same five samples.
    diss = params.numerics.disp_vp * pre.species.abs_dum2_vp / pre.grid.dvp
    local = _velocity_rate(df, sbp.skew_taps, diss, mesh)
    lift = sbp.skew_lift + 0.5 * sbp.stream_v * sbp.stream_gradient
    adjoint = pre.fields.field_vp * _adjoint_response(t, psi, pre)
    result = orbit + local + lift * psi - 0.5 * adjoint * sbp.inv_metric
    if sbp.damping is SBPDamping.UPWIND or (
        isinstance(params.numerics.disp_par, (int, float)) and params.numerics.disp_par == 0
    ):
        return result

    # The spatial operator commutes with the v sum, but not with the mu sum,
    # gyroaverage, geometry factors or the zonal surface solve.
    if sbp.speed_v is not None:
        q = speed_q
    projected = _project(_curvature_rate(q, sbp), pre)
    return result - (params.numerics.disp_par / 12) * sbp.maxwell * projected
