"""Perpendicular triads with independent analytic parallel products on both parity grids."""

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from verification import coupling
from verification.checkerboard import observed
from verification.staggered import Nodal, quadrature

from .response import Discrete, Slab, model


def parents(g):
    """One even and one odd distribution per species, with their own field solves."""
    v = np.asarray(g["vpgr"])[:, None]
    y = 2 * np.asarray(g["mugr"])
    fm = np.exp(-v * v - y) / np.pi**1.5
    basis = np.zeros((2, 2, 2, len(v), len(y)), complex)
    basis[0, 0, 0] = (1 + 0.3j) * fm
    basis[1, 0, 1] = (0.4 - 0.8j) * (y - 0.3) * fm
    basis[:, 1] = basis[:, 0] * v
    return basis


def potential(g, k, basis, em):
    template = model("AB" if em else "K2")
    species = tuple((*sp, 1.0, 0.0, 0.0) for sp in coupling.SPECIES)
    slab = Slab(replace(template.point, species=species, k=k), template.fields)
    nv, nm = basis.shape[-2:]
    ref = Discrete(slab, nv, nm, 5.0)
    fields = (basis.reshape(-1, len(ref.mass)) * ref.mass) @ ref.field.T
    factors = coupling.potential_factors(g, k)[: len(slab.fields)]
    return (fields @ factors.reshape(len(factors), -1)).reshape(basis.shape)


def transfer(n, *, zonal, em):
    """Compare all signed parents with the sampled product and its Galerkin truncation."""
    width, ny = (2, 2) if zonal else (1, 3)
    g, p = coupling.kinetic_slab(6, 3, ns=n, width=width, ny=ny, electromagnetic=em)
    g = quadrature(g)
    op = Nodal(g, p, closure=0.0, constrain_origin=False)
    basis = parents(g)
    ky = 0.8 / (ny - 1)
    chi = potential(g, np.hypot(0.6, ky), basis, em)
    basis, chi = (x[..., op.nv // 2 :, :] for x in (basis, chi))
    determinant = 2 * 0.6 * ky * (-1 if zonal else 1)
    px, qx = width + 1, width - 1
    kx, iy = (4, 0) if zonal else (1, 2)
    centres = jnp.arange(n)
    faces = jnp.arange(n + 1) - 0.5

    @jax.jit
    @jax.vmap
    def measure(args):
        a, b, j, k = args
        state = []
        for parity, (shape, grid) in enumerate(zip(op.shapes, (centres, faces), strict=True)):
            x = jnp.zeros(shape, dtype=jnp.complex128)
            u = jnp.asarray(basis[0])[a, ..., None] * jnp.exp(2j * jnp.pi * j * grid / n)
            v = jnp.asarray(basis[1])[b, ..., None] * jnp.exp(2j * jnp.pi * k * grid / n)
            x = x.at[..., px, 1].set(jnp.where(a == parity, u, 0))
            x = x.at[..., qx, 1].set(jnp.where(b == parity, v.conj() if zonal else v, 0))
            state.append(x)
        rate = op.project(op.bracket(state, op.lift(state)[1]))
        target = determinant * (
            jnp.asarray(chi[0])[a] * jnp.asarray(basis[1])[b]
            - jnp.asarray(chi[1])[b] * jnp.asarray(basis[0])[a]
        )
        theta = 2 * jnp.pi * (j + k) / n
        t = jnp.where((a == 1) & (b == 1), theta, 2 * jnp.pi * jnp.where(a == 0, j, k) / n)
        gain = jnp.where(a + b == 0, 1.0, (9 * jnp.cos(t / 2) - jnp.cos(3 * t / 2)) / 8)
        supported = 2 * abs(j + k) <= n
        errors = jnp.zeros(3)
        scale = 0.0
        for parity, (r, grid) in enumerate(zip(rate, (centres, faces), strict=True)):
            y = jnp.where((a + b) % 2 == parity, target[..., None] * jnp.exp(1j * theta * grid), 0)
            full = jnp.zeros_like(r).at[..., kx, iy].set(y)
            if zonal:
                full = full.at[..., 0, 0].set(y.conj())
            for i, factor in enumerate((gain, 1.0, supported)):
                errors = errors.at[i].add(jnp.sum(abs(r - factor * full) ** 2))
            scale += jnp.sum(abs(full) ** 2)
        return jnp.sqrt(errors / jnp.where(scale > 0, scale, 1)), jnp.sqrt(scale)

    modes = range(-(n // 2), n // 2 + 1)
    # electrostatic odd-odd parents have no potential
    cases = np.array(
        [v for v in product(range(2), range(2), modes, modes) if em or sum(v[:2]) != 2]
    )
    rows = []
    for start in range(0, len(cases), 8):
        batch = cases[start : start + 8]
        error, scale = map(np.asarray, measure(jnp.asarray(batch)))
        for (a, b, j, k), values, amp in zip(batch, error, scale, strict=True):
            rows.append(
                {
                    "parities": [a, b],
                    "parents": [j, k],
                    "daughter": j + k,
                    "wrapped": 2 * abs(j + k) > n,
                    "amplitude": amp,
                    "stencil_error": values[0],
                    "sampled_error": values[1],
                    "galerkin_error": values[2],
                }
            )
    return rows


def triads(operator, ns, zonal, em):
    """Yield the largest error over all pairs of parent harmonics and parities.

    The bracket has no numerical loss, so the damping of ``operator`` is not used.
    """
    rows = transfer(ns, zonal=zonal, em=em)
    if min(r["amplitude"] for r in rows) == 0:
        raise ValueError("A pair of parents has no product")

    def largest(key, group):
        return np.max([r[key] for r in group])

    yield observed("stencil", largest("stencil_error", rows))
    even = [r for r in rows if sum(r["parities"]) == 0]
    yield observed("even_product", largest("sampled_error", even))
    smooth = [r for r in rows if max(map(abs, r["parents"])) <= 1]
    yield observed("smooth_product", largest("sampled_error", smooth))
    resolved = [r for r in rows if not r["wrapped"]]
    yield observed("resolved_product", largest("sampled_error", resolved))
    yield observed("aliased_product", largest("galerkin_error", [r for r in rows if r["wrapped"]]))
