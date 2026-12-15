"""Instantaneous nonlinear free-energy redistribution on refined kinetic grids."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.collisions import collision_term
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.sbp_parallel import sbp_moments, sbp_parallel_rhs
from verification.sbp_slab import evolve
from workflows.core import write_json
from workflows.sbp.archive import CASES, setup, source
from workflows.sbp.metrics import (
    dual,
    energy_coordinates,
    heat,
    project,
    rhs,
    spectrum_energy,
    work,
)


@jax.jit
def bracket(u, g, p, pre):
    ops = create_ops(pre, p)
    return ops.nonlinear_term_iii(u, calculate_phi(g, u, params=p, pre=pre), g)


@jax.jit
def orbit(u, g, p, pre):
    phi = calculate_phi(g, u, params=p, pre=pre)
    v = sbp_parallel_rhs(u, phi, None, p, pre, sbp_moments(u, pre))
    return jnp.where(pre.sbp.active, v, 0)


@jax.jit
def collisions(u, _g, p, pre):
    return jnp.where(pre.sbp.active, collision_term(u, p, pre.collisions), 0)


@jax.jit
def bands(u, v, g, p, pre):
    return jax.jvp(lambda x: spectrum_energy(x, g, p, pre), (u,), (v,))


def cosine_basis(norm):
    """Nested SBP-weighted cosine spaces with no periodic end identification."""
    w = np.asarray(norm).reshape(-1)
    n = len(w)
    angle = np.pi * (np.arange(n) + 0.5)[:, None] * np.arange(n) / n
    return np.linalg.qr(np.sqrt(w[:, None]) * np.cos(angle))[0].T


@jax.jit
def cosine_work(u, v, basis, g, p, pre):
    """Mode work for each kinetic species and the electrostatic field."""

    def spectrum(x):
        kinetic, field = energy_coordinates(x, g, p, pre)

        def transform(z):
            return abs(jnp.einsum("ij,...jxy->...ixy", basis, z)) ** 2 / 2

        return jnp.vstack((transform(kinetic).sum((1, 2, 4, 5)), transform(field).sum((1, 2))))

    return jax.jvp(spectrum, (u,), (v,))


@jax.jit
def power(u, v, g, p, pre):
    h, _ = dual(u, g, p, pre)
    return jnp.vdot(h, v).real


def sample(u, fine, coarse):
    g, p, _ = coarse
    y = project(u, 18, g).block_until_ready()
    budget = {k: float(v) for k, v in work(y, *coarse).items()}
    row = dict(coarse=budget, heat=np.asarray(heat(u, *fine)).tolist())
    nl = bracket(u, *fine)
    energy, transfer = map(np.asarray, bands(u, nl, *fine))
    row.update(energy=energy.tolist(), transfer=transfer.tolist(), net=float(power(u, nl, *fine)))

    basis = cosine_basis(fine[2].sbp.norm)
    ce, ct = map(np.asarray, cosine_work(u, nl, basis, *fine))
    row.update(cosine_energy=ce.tolist(), cosine_transfer=ct.tolist())
    np.testing.assert_allclose(ce.sum(), energy.sum(), rtol=1e-11)
    for t in (transfer, ct):
        np.testing.assert_allclose(t.sum(), row["net"], atol=1e-11 * np.abs(t).sum())

    def defect(v, operator):
        restricted = project(v, 18, g)
        return float(power(y, restricted - operator(y, *coarse), *coarse))

    budget["nonlinear_defect"] = defect(nl, bracket)
    del nl
    budget["orbit_defect"] = defect(orbit(u, *fine), orbit)
    budget["collisional_defect"] = defect(collisions(u, *fine), collisions) if p.collisions else 0.0
    budget["total_defect"] = defect(rhs(u, *fine), rhs)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("n", type=int, choices=[36, 72, 108])
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--substeps", type=int, default=8)
    args = parser.parse_args()
    if args.windows < 0 or args.substeps < 1:
        parser.error("need nonnegative windows and positive substeps")
    scheme = "sbp_4_2_linked"
    coarse = setup(args.case, 18, scheme, None)
    fine = setup(args.case, args.n, scheme, None)
    g = coarse[0]
    with np.load(source(args.case)[1]) as data:
        x = jnp.asarray(data["df"])
    x = x.at[..., int(g["ixzero"]), 0].set(0)
    u = project(x, args.n, g).block_until_ready()
    del x
    steps = args.substeps * (args.n // 18)
    rows = []
    for i in range(args.windows + 1):
        if i:
            u = evolve(u, *fine, 0.001 / steps, steps).block_until_ready()
        row = sample(u, fine, coarse)
        row["time"] = 0.001 * i
        rows.append(row)
        print(i, row["net"], row["coarse"], flush=True)
        write_json(args.out, dict(case=args.case, n=args.n, dt=0.001 / steps, rows=rows))


if __name__ == "__main__":
    main()
