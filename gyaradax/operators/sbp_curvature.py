"""Projected SBP curvature in kinetic mass coordinates on nonzero Fourier modes."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.core.sbp import CurvatureFactors
from gyaradax.operators.poisson import ADIABATIC_SURFACE_FLOOR
from gyaradax.operators.sbp_parallel import (
    _curvature_taps,
    _field_diagonal,
    _linked,
    _mode_response,
    _neighbours,
)


def curvature_weights(weight, shape):
    """Broadcast the scalar row weights to all cells, including the origin."""
    weight = np.asarray(weight)
    if weight.dtype.kind not in "iuf":
        raise ValueError("Curvature row weights must be real numbers")
    if weight.shape not in ((), shape[:1], shape):
        raise ValueError(f"Expected a scalar curvature weight or shape {shape[:1]} or {shape}")
    weight = weight.astype(np.float64, copy=False)
    if weight.ndim == 1:
        weight = weight[:, None, None]
    if not np.all(np.isfinite(weight) & (weight >= 0)):
        raise ValueError("Curvature row weights must be finite and nonnegative")
    return np.broadcast_to(weight, shape)


def _row_taps(weight, sbp):
    """Build the four off-centre taps of -N^-1 L^T C L across reciprocal links."""
    rows = jnp.where(sbp.active, weight, 0)
    halo = jnp.concatenate((_linked(rows[-1:], sbp.minus), rows, _linked(rows[:1], sbp.plus)))
    return jnp.stack(_curvature_taps(replace(sbp, curvature_rows=halo))) / sbp.norm


def _even_factors(columns, rows, profile, nmu):
    """Reduce the charge and pressure metric in the span of the even field rows.

    The SVD retains singular values above the largest times the larger
    matrix dimension times FP64 epsilon. Zero columns pad deficient cells.
    """
    ns, _, rank = rows.shape

    def reduce(table):
        full = table.reshape(ns, -1, len(profile), nmu, rank)
        return np.einsum("savmr,v->samr", full, profile).reshape(ns, -1, rank)

    sources = reduce(rows)
    scale = np.max(abs(sources), axis=1, keepdims=True)
    scaled = sources / np.where(scale > 0, scale, 1)
    basis, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    cutoff = np.finfo(float).eps * max(scaled.shape[1:]) * singular[:, :1]
    basis *= (singular > cutoff)[:, None, :]
    left, right = basis.mT @ reduce(columns), basis.mT @ sources
    metric = np.eye(basis.shape[-1]) + left @ right.mT
    values, vectors = np.linalg.eigh(metric)
    if np.any(values <= 0):
        raise ValueError("Curvature requires positive cell energy")
    root = np.sqrt(values)[:, None, :]
    return basis, (vectors * root) @ vectors.mT, (vectors / root) @ vectors.mT, left, right


def _surface_vector(left, right, inverse, ell, correction, diagonal, norm):
    """Factor the zonal metric as S0 (I + v v^T N) S0 in reduced field coordinates."""
    lift = left[..., 0] / ell[:, None]
    dual = right[..., 0] * (correction * ell)[:, None]
    weighted = norm[:, None] * lift
    if not np.any(weighted):
        return np.zeros_like(lift)
    ratio = np.vdot(weighted, dual) / np.vdot(weighted, weighted)
    if ratio < 0 or not np.allclose(
        dual, ratio * weighted, rtol=2e-12, atol=2e-13 * abs(dual).max()
    ):
        raise ValueError("Nonreciprocal zonal field response")
    if abs(diagonal) < ADIABATIC_SURFACE_FLOOR:
        diagonal = 1.0
    return np.einsum("sij,sj->si", inverse, lift) * np.sqrt(ratio / diagonal)


def precompute_curvature(geometry, params, pre, weight):
    """Prepare projected curvature for an explicit scalar weight per second-difference row.

    Args:
        geometry: Geometry used for the SBP precompute.
        params: Parameters of the stage field solve.
        pre: Prepared SBP coefficients including the validated cell metric.
        weight: Nonnegative scalar, parallel profile, or (s, kx, ky) array.
            Includes the entire strength, with no implicit speed or normalization.

    Returns:
        Compact JAX factors for the regular modes. The Fourier origin has zero rate.
    """
    sbp = pre.sbp
    weight = curvature_weights(weight, (len(sbp.norm), *sbp.active.shape))
    if params.physics.non_linear:
        iy = pre.grid.iyzero
        if abs(np.ravel(geometry["krho"])[iy]) < 1e-10 and not np.array_equal(
            weight[:, :, iy], weight[:, ::-1, iy]
        ):
            raise ValueError("Nonlinear curvature weights must be even in kx at ky=0")
    taps = _row_taps(weight, sbp)
    profile_rows = weight[:, :1, :1]
    shared_rows = None
    if np.all(weight == profile_rows):
        shared_rows = np.concatenate((profile_rows[-1:], profile_rows, profile_rows[:1]))
    v = np.asarray(geometry["vpgr"]).ravel()
    velocity_mass = np.asarray(geometry["intvp"]).ravel() * np.exp(v**2)
    charge = np.asarray(pre.fields.field_vp).ravel()
    nmu = sbp.mass.shape[-4]
    nsp = int(np.prod(sbp.mass.shape[:-5]))
    even_fields = 1 + int(params.physics.nlbpar)
    even_rank = min(nsp * nmu, even_fields)
    rank = even_rank + int(params.physics.nlapar)
    weights = [charge]
    ratios = np.ones((nsp, 1 + int(params.physics.nlapar)))
    if params.physics.nlapar:
        current = np.asarray(pre.fields.apar_v_weight).reshape(nsp, len(v))
        # each species uses a scalar multiple of the same current quadrature
        reference = current[np.argmax(np.linalg.norm(current, axis=1))]
        pivot = np.argmax(abs(reference))
        if reference[pivot] != 0:
            np.divide(
                reference[pivot], current[:, pivot], out=ratios[:, 1], where=current[:, pivot] != 0
            )
            weights.append(reference)
        else:
            # no current response at zero beta
            ratios[:, 1] = 0
            weights.append(v * charge)
    profile, triangular = np.linalg.qr(np.stack(weights, axis=1) / np.sqrt(velocity_mass[:, None]))
    # E^T sqrt(M_v) = R^-T W^T for the weighted charge and current columns W
    transforms = np.linalg.solve(triangular.T, np.eye(len(weights))) * ratios[:, None, :]
    lift = profile.T / np.sqrt(velocity_mass)
    shape = taps.shape[1:]
    basis = np.zeros((nsp, len(weights), nmu, rank, *shape))
    root = np.zeros((rank, rank, *shape))
    inverse = np.zeros_like(root)
    cells = _mode_response(pre, params, sbp.mass, sbp.maxwell)
    if params.physics.nlapar:
        skin = np.asarray(pre.fields.kperp_sq).reshape(shape) / np.asarray(pre.fields.apar_diag)
    surface = surface_root = None
    if pre.fields.phi_corr_weight is not None:
        ell = np.asarray(_field_diagonal(pre, params)).reshape(shape)
        correction = np.asarray(pre.fields.phi_corr_weight).reshape(shape)
        diagonal = np.asarray(
            pre.fields.phi_tmp_e / pre.fields.phi_de_e - jnp.sum(pre.fields.phi_corr_weight, axis=2)
        ).reshape(shape[1:])
        surface = np.zeros((rank, *shape))
    for ix, iy in np.argwhere(np.asarray(sbp.active)):
        _, _, columns, rows = cells(ix, iy)
        b, s, inv, left, right = _even_factors(
            columns[..., :even_fields], rows[..., :even_fields], profile[:, 0], nmu
        )
        basis[:, 0, :, :even_rank, :, ix, iy] = b.transpose(1, 2, 0).reshape(
            nsp, nmu, even_rank, -1
        )
        root[:even_rank, :even_rank, :, ix, iy] = np.moveaxis(s, 0, -1)
        inverse[:even_rank, :even_rank, :, ix, iy] = np.moveaxis(inv, 0, -1)
        if params.physics.nlapar:
            # the current is orthogonal to the even fields in the validated cell metric
            current_row = rows[..., -1].reshape(shape[0], nsp, len(v), nmu)
            odd = np.einsum("savm,v->ams", current_row, profile[:, 1])
            norm = np.linalg.norm(odd, axis=(0, 1))
            basis[:, 1, :, -1, :, ix, iy] = odd / np.where(norm > 0, norm, 1)
            energy = np.where(norm > 0, skin[:, ix, iy], 1.0)
            if not np.all(np.isfinite(energy) & (energy > 0)):
                raise ValueError("Curvature requires positive current energy")
            update = np.einsum("sv,sv->s", rows[..., -1], columns[..., -1])
            if not np.allclose(update, energy - 1, rtol=0, atol=2e-13):
                raise ValueError("Ampère diagonal and mixed-variable skin response disagree")
            factor = np.sqrt(energy)
            root[-1, -1, :, ix, iy] = factor
            inverse[-1, -1, :, ix, iy] = 1 / factor
        if surface is not None and np.any(correction[:, ix, iy]):
            surface[:even_rank, :, ix, iy] = _surface_vector(
                left,
                right,
                inv,
                ell[:, ix, iy],
                correction[:, ix, iy],
                diagonal[ix, iy],
                np.asarray(sbp.norm).ravel(),
            ).T
    if surface is not None:
        surface_root = np.sqrt(1 + np.sum(surface**2 * np.asarray(sbp.norm), axis=(0, 1)))
    factors = CurvatureFactors(
        profile, transforms, lift, basis, root, inverse, taps, shared_rows, surface, surface_root
    )
    return jax.tree.map(jnp.asarray, factors)


def _transform(m, factors, norm, *, inverse=False):
    """Apply the local energy root and the rank-one surface root in factor order."""
    if not inverse:
        m = jnp.einsum("ij...,j...->i...", factors.root, m)
    v = factors.surface
    if v is not None:
        d = factors.surface_root
        alpha = -1 / (d * (1 + d)) if inverse else 1 / (1 + d)
        m = m + v * (alpha * jnp.sum(v * norm * m, axis=(0, 1)))
    if inverse:
        m = jnp.einsum("ij...,j...->i...", factors.inverse, m)
    return m


def curvature_stencil(f, sbp, factors):
    return sum(t * (u - f) for t, u in zip(factors.taps, _neighbours(f, sbp)))


def curvature_correction(compact, sbp, factors):
    """Apply the field projection and its complement in reduced mass coordinates."""

    def spatial(f):
        return curvature_stencil(f, sbp, factors)

    def project(y):
        return jnp.sum(factors.basis * y[:, :, :, None], axis=(0, 1, 2))

    def lift(m):
        return jnp.sum(factors.basis * m, axis=3)

    m = project(compact)
    field = lift(m)
    energy = lift(_transform(m, factors, sbp.norm))
    damped = _transform(project(spatial(energy)), factors, sbp.norm, inverse=True)
    return -spatial(field) + lift(damped - project(spatial(compact - field)))


def curvature_rate(g, sbp, factors):
    """Apply projected curvature to mixed g, with no origin or physical face penalty.

    In mass coordinates let R = -N^-1 L^T C L and U = E B. With y = E^T x
    and m = B^T y the rate is R x + E [-R B m + B (S^-1 B^T R B S m
    - B^T R (y - B m))]. Only the first term needs a distribution stencil.
    """

    mass_root = jnp.sqrt(sbp.mass)
    x = mass_root * g
    full = x.reshape(-1, *x.shape[-5:])
    compact = jnp.einsum("vd,avm...->adm...", factors.profile, full)
    correction = curvature_correction(compact, sbp, factors)
    lifted = jnp.einsum("vd,adm...->avm...", factors.profile, correction)
    return (curvature_stencil(x, sbp, factors) + lifted.reshape(x.shape)) / mass_root
