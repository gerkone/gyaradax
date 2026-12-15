"""Projection, free energy and tendency errors for matched kinetic grids."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.core.config import ParallelClosure
from gyaradax.diagnostics.fluxes import get_integrals
from gyaradax.operators.poisson import calculate_phi


def share(x, axis=0):
    a = np.moveaxis(np.asarray(x), axis, 0)
    alt = a[::2].sum(0) - a[1::2].sum(0)
    return float(np.sum(abs(alt) ** 2) / max(len(a) * np.sum(abs(a) ** 2), 1e-300))


def relative(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))


@jax.jit
def rhs(u, g, p, pre):
    ops = create_ops(pre, p)
    r, phi, _, _ = ops.linear_stage(u, g, p)
    if p.non_linear:
        r += ops.nonlinear_term_iii(u, phi, g)
    return r


def transfer_matrix(src, dst):
    """Fit the common Fourier space on a block and its two linked neighbours.

    Retain the sine quadrature at the coarse Nyquist frequency (cell centres).
    Use the source SBP quadrature for least squares. Only the middle block
    is evaluated, avoiding a periodic identification of individual kx blocks.
    """
    from gyaradax.operators.sbp_parallel import block_weights

    edge = 3 * min(src, dst) // 2

    def basis(n):
        theta = 2 * np.pi * (np.arange(3 * n) + 0.5)[:, None] / (3 * n)
        return np.hstack([np.cos(theta * np.arange(edge)), np.sin(theta * np.arange(1, edge + 1))])

    f = basis(src)
    w = np.tile(block_weights(ParallelClosure.SBP_4_2_LINKED, src), 3)
    return basis(dst)[dst : 2 * dst] @ np.linalg.solve((f.T * w) @ f, f.T * w)


@jax.jit
def transfer(u, matrix, minus, plus):
    # Reflect at a true open end to avoid identifying the two ends of a chain.
    def neighbour(link, edge):
        other = u[..., jnp.maximum(link, 0), jnp.arange(link.shape[1])]
        return jnp.where(link >= 0, other, edge)

    a, b, c = jnp.split(matrix, 3, axis=1)

    def apply(m, x):
        return jnp.einsum("ij,...jxy->...ixy", m, x)

    edge = u[..., ::-1, :, :]
    return apply(a, neighbour(minus, edge)) + apply(b, u) + apply(c, neighbour(plus, edge))


def project(u, dst, g):
    if u.shape[-3] == dst:
        return u
    m = transfer_matrix(u.shape[-3], dst)
    return transfer(u, jnp.asarray(m), g["ixminus"], g["ixplus"])


def dual(u, g, p, pre):
    sbp = pre.sbp
    phi = calculate_phi(g, u, params=p, pre=pre)
    h = u + sbp.maxwell * pre.species.bessel * phi
    return sbp.mass * sbp.norm * g["parseval"] * h, phi


@jax.jit
def measures(u, g, p, pre):
    h, phi = dual(u, g, p, pre)
    return jnp.stack([jnp.vdot(h, u).real, jnp.sum(abs(phi) ** 2 * pre.sbp.norm * g["parseval"])])


@jax.jit
def gram_by_ky(b, e, g, p, pre):
    hb, _ = dual(b, g, p, pre)
    he, _ = dual(e, g, p, pre)

    def inner(x, y):
        return (x.conj() * y).real.sum(axis=tuple(range(x.ndim - 1)))

    return jnp.stack([inner(hb, b), inner(hb, e), inner(he, e)], axis=1)


def fit(terms):
    bb, be, ee = map(float, terms)
    if min(bb, ee) <= 1e-28:
        return {"d": None, "remaining": None}
    d = max(0.0, be / bb)
    return {
        "d": d,
        "remaining": float(np.sqrt(max(0.0, 1 - d * be / ee))),
        "cosine": be / np.sqrt(bb * ee),
    }


def tendency_terms(u, y, fine, coarse):
    """Gram entries for the exact filter direction and missing coarse tendency."""
    g, p, pre = coarse
    r = rhs(y, *coarse)
    b = rhs(y, g, replace(p, disp_par=1.0), pre) - r
    e = project(rhs(u, *fine), y.shape[-3], g) - r
    return np.asarray(gram_by_ky(b, e, *coarse))


def fit_windows(rows):
    """Give each nonzero discrepancy equal weight in the relative squared error."""
    grams = np.array([row["gram"] for row in rows])
    sample = grams[grams[:, 2] > 1e-28]
    if not len(sample):
        return fit((0, 0, 0))
    return fit(np.mean(sample / sample[:, 2, None], axis=0))


@jax.jit
def work(u, g, p, pre):
    from gyaradax.operators.collisions import collision_term
    from gyaradax.operators.sbp_parallel import (
        _neighbours,
        _upwind_rate,
        sbp_moments,
        sbp_parallel_rhs,
    )

    h, phi = dual(u, g, p, pre)
    sbp = pre.sbp

    def power(f):
        return jnp.vdot(h, jnp.where(sbp.active, f, 0)).real

    face = power(sbp_parallel_rhs(u, phi, None, replace(p, disp_par=0.0), pre, sbp_moments(u, pre)))
    coll = power(collision_term(u, p, pre.collisions)) if p.collisions else jnp.array(0.0)
    if p.sbp_damping == "upwind":
        x = sbp.amplitude * (u + sbp.maxwell * pre.species.bessel * phi)
        filt = power(_upwind_rate(x, sbp))
    else:
        _, left, right, _ = _neighbours(u, sbp)
        delta = left - 2 * u + right
        delta = delta.at[..., 0, :, :].multiply(sbp.minus >= 0)
        delta = delta.at[..., -1, :, :].multiply(sbp.plus >= 0)
        filt = -jnp.sum(sbp.mass * pre.species.abs_dum2_par * g["parseval"] * abs(delta) ** 2) / 12
    return {
        "face": face,
        "collisions": coll,
        "unit_filter": filt,
        "energy": 0.5 * jnp.vdot(h, u).real,
    }


@jax.jit
def heat(u, g, p, pre):
    return get_integrals(u, g, p, pre)[1][:, 1]


def energy_coordinates(u, g, p, pre):
    """Kinetic and field coordinates whose squared norms sum to twice W."""
    sbp = pre.sbp
    phi = calculate_phi(g, u, params=p, pre=pre)
    weight = sbp.norm * g["parseval"]
    field = -pre.fields.phi_diag / (g["bn"] * abs(g["ffun"]))[:, None, None]

    return (
        jnp.sqrt(weight * sbp.mass) * u,
        jnp.sqrt(weight * jnp.where(sbp.active, field, 0)) * phi,
    )


@jax.jit
def spectrum_energy(u, g, p, pre):
    """Parseval partition of W within each block after quadrature weighting.

    The block Fourier index measures banding, not a global eigenmode on an open chain.
    Both positive contributions sum to the same kinetic electrostatic SBP energy.
    """
    kinetic, field = energy_coordinates(u, g, p, pre)

    def power(x):
        return abs(jnp.fft.fft(x, axis=-3, norm="ortho")) ** 2 / 2

    energy = power(kinetic).sum((0, 1, 2)) + power(field)
    by_ky = energy.sum(axis=1)
    return jnp.stack([by_ky[:, 0], by_ky[:, 1:].sum(axis=1)])


def diagnostic(u, block):
    g, p, pre = block
    phi = np.asarray(calculate_phi(g, u, params=p, pre=pre))
    result = {k: float(v) for k, v in work(u, *block).items()}
    bands = np.asarray(spectrum_energy(u, *block))
    np.testing.assert_allclose(bands.sum(), result["energy"], rtol=3e-11)
    result["block_energy"] = bands.tolist()
    result.update(
        heat=np.asarray(heat(u, *block)).tolist(), nyquist=[share(phi[..., 0]), share(phi[..., 1:])]
    )
    return result


def error(u, ref, block):
    du = np.sqrt(np.asarray(measures(u - ref, *block)) / np.asarray(measures(ref, *block)))
    dq = np.abs(np.asarray(heat(u, *block)) / np.asarray(heat(ref, *block)) - 1)
    return np.r_[du, dq].tolist()


def smooth_seed(x, s):
    """Project each velocity and Fourier component onto a smooth block envelope."""
    weight = jnp.cos(jnp.pi * s[:, None, None]) ** 4
    return jnp.sum(x * weight, axis=-3, keepdims=True) / jnp.sum(weight**2)


def smooth_state(seed, s):
    # The envelope and its first three derivatives vanish at both ends.
    return seed * jnp.cos(jnp.pi * s[:, None, None]) ** 4


def potential_errors(u, ref, block):
    g, p, pre = block
    phi = calculate_phi(g, u, params=p, pre=pre)
    target = calculate_phi(g, ref, params=p, pre=pre)
    weight = pre.sbp.norm * g["parseval"]

    def power(x):
        by_ky = jnp.sum(weight * abs(x) ** 2, axis=(0, 1))
        return jnp.stack([by_ky[0], by_ky[1:].sum()])

    return np.sqrt(np.asarray(power(phi - target)) / np.asarray(power(target))).tolist()
