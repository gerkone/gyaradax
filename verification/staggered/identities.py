"""Staggered identities on periodic and open field lines."""

import jax.numpy as jnp
import numpy as np

from verification import orbit_theory as ot

from .chain import dense
from .grid import quadrature
from .operator import Reference


def minimum_work(table):
    """Return the worst unit-norm work relative to each local symmetric form's norm."""
    a = np.asarray(table)
    spectrum = np.linalg.eigvalsh((a + a.swapaxes(-1, -2)) / 2)
    scale = np.max(abs(spectrum), axis=-1)
    return float(np.min(spectrum[..., 0] / np.maximum(scale, np.finfo(float).tiny)))


def identities(n, me, shear, collisions, rotation):
    """Check all-plane staggered work with open links, periodic zonals and constrained origin."""
    from gyaradax.core.params import GKParams
    from gyaradax.geometry import compute_geometry

    rng = np.random.default_rng(413)
    errors, checks, work = {}, {}, {}
    damping = {"spatial_damping": 0.1, "velocity_damping": 1.0}

    def record(label, value):
        errors[label] = float(value)
        checks[label] = bool(abs(value) < 1e-10)

    def inner(x, y):
        return sum(np.vdot(a, b) for a, b in zip(x, y, strict=True))

    def difference(x, y):
        return np.sqrt(
            sum(np.linalg.norm(a - b) ** 2 for a, b in zip(x, y, strict=True)) / abs(inner(x, x))
        )

    def sample(op):
        raw = []
        for shape, grid in zip(op.shapes, op.grids, strict=True):
            x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            x[..., 0] += x[..., ::-1, 0].conj()
            raw.append(x * grid.fm)
        return op.project(raw)

    for model in ("circ", "miller"):
        g = compute_geometry(
            ot.Q,
            shear,
            ot.EPS,
            n,
            3,
            3,
            10,
            3,
            krhomax=0.3,
            **({"ikxspace": 1} if shear else {"kxmax": 0.6}),
            vpar_max=4.0,
            geom_type=model,
            **({"kappa": ot.KAPPA} if model == "miller" else {}),
        )
        g = quadrature(g)
        for fields in ("adiabatic", "ES", "A", "B", "AB"):
            label = f"{model} {fields} "
            if fields != "adiabatic":
                m = jnp.array([1.0, me])
                species = {
                    "adiabatic_electrons": False,
                    "mas": m,
                    "vthrat": 1 / jnp.sqrt(m),
                    "de": jnp.ones(2),
                    "tmp": jnp.ones(2),
                    "signz": jnp.array([1.0, -1.0]),
                    "rlt": jnp.zeros(2),
                    "rln": jnp.zeros(2),
                }
            else:
                species = {"rln": 0.0, "rlt": 0.0}
            p = GKParams(
                backend="jax",
                sbp_disp=0.0,
                sbp_origin="frozen",
                disp_x=0.0,
                disp_y=0.0,
                disp_vp=0.0,
                non_linear=True,
                vcor=rotation,
                collisions=collisions,
                coll_mass_conserve=True,
                coll_freq_override=True,
                coll_freq=0.03,
                mixed_precision=False,
                beta=0.01,
                nlapar="A" in fields,
                nlbpar="B" in fields,
                **species,
            )
            op = Reference(g, p, **damping, constrain_origin=True)

            x, y = sample(op), sample(op)
            dual = op.dual(x)
            h = op.lift(x)[0]
            terms, powers = op.parts(x)
            if collisions:
                power = label + "collision loss"
                work[power] = float(powers["collisions"])
                checks[power] = work[power] >= 0
                for grid, table in zip(("centre", "face"), op.tables, strict=True):
                    key = label + grid + " minimum relative work"
                    matrix = table.dense()
                    work[key] = minimum_work(matrix)
                    checks[key] = work[key] >= -matrix.shape[-1] * np.finfo(float).eps
            for key, term in terms.items():
                norm = sum(np.sum(abs(a * b)) for a, b in zip(dual, term, strict=True))
                residual = abs(inner(dual, term).real + powers.get(key, 0.0))
                record(label + key, residual / max(norm, np.finfo(float).tiny))
            record(
                label + "reciprocity",
                abs(inner(dual, y) - inner(x, op.dual(y)))
                / np.sqrt(abs(inner(dual, x) * inner(op.dual(y), y))),
            )
            rate = op.rhs(x)
            record(
                label + "total",
                abs(inner(dual, rate).real + sum(powers.values())) / sum(map(abs, powers.values())),
            )
            record(label + "project", difference(rate, op.project(rate)))
            for chain, apply in op.bracket.maps:
                a = chain.grid
                shift = dense(apply, a.n)
                adjoint = (shift.T * a.wf) / a.wc[:, None]
                for degree in range(1 if a.closed else 2):
                    u, v = (a.x / a.n) ** degree, (a.y / a.n) ** degree
                    name = f"{label}bracket moment {degree} blocks {a.blocks} closed {a.closed}"
                    record(name, max(np.max(abs(shift @ u - v)), np.max(abs(adjoint @ v - u))))
            for name, (e, o) in (("state ", x), ("rate ", rate)):
                key = label + name
                faces = np.asarray(o)
                jump = max(
                    np.max(abs(faces[..., -1, i, j] - faces[..., 0, k, j])) for i, k, j in op.links
                )
                record(key + "face continuity", jump / np.max(abs(faces)))
                charge = np.asarray(op.c.mass * op.c.fz * e[op.ix])
                axes = tuple(range(charge.ndim - 3))
                rho = charge.sum(axis=axes)
                if p.adiabatic_electrons:
                    rho = rho.sum()
                else:
                    current = np.asarray(op.f.mass * op.f.fz * op.f.pre.species.upar * o[op.ix])
                    j = current.sum(axis=axes)[1:]
                    if not p.nlapar:
                        j -= j.mean()
                    record(key + "current", np.max(abs(j)) / abs(current).sum())
                record(key + "charge", np.max(abs(rho)) / abs(charge).sum())
            for chain in op.chains:
                a = chain.grid
                result = a.check()
                tag = f"{label}blocks {a.blocks} closed {a.closed}"
                checks[tag] = bool(
                    result["rank"] == a.n - 1
                    and result["divergence_rank"] == a.n - int(a.closed)
                    and max(result["balance"], result["moments"]) < 1e-11
                    and len(a.y) == a.n + int(not a.closed)
                )
                if not a.closed:
                    continue
                e = chain.gather(np.asarray(x[0] / op.c.fm), 0)
                o = chain.gather(np.asarray(h[1] / op.f.fm), 1)
                (even, odd), _ = chain.stream(np.ones_like(e), o)
                for path, iy, u, v, w in zip(chain.paths, chain.iys, o, even, odd, strict=True):
                    record(
                        label + f"equilibrium {path} {iy}",
                        np.max(abs(w)) / np.max(abs(chain.current)),
                    )
                    expected = a.qt((chain.current * u).sum(axis=1, keepdims=True))[:, 0]
                    record(
                        label + f"continuity {path} {iy}",
                        np.max(abs(v.sum(axis=1) - expected)) / np.sum(abs(v)),
                    )
    return {
        "ns": n,
        "me": me,
        "shear": shear,
        "collisions": collisions,
        "vcor": rotation,
        **damping,
        "errors": errors,
        "collision_work": work,
        "checks": checks,
    }
