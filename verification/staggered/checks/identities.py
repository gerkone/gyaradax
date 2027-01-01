"""Staggered identities on periodic and open field lines."""

import jax.numpy as jnp
import numpy as np

from verification.checkerboard import observed
from verification.staggered import GXHyperviscosity, Nodal

from . import linked


def minimum_work(table):
    """Return the worst unit-norm work relative to each local symmetric form's norm."""
    a = np.asarray(table)
    spectrum = np.linalg.eigvalsh((a + a.swapaxes(-1, -2)) / 2)
    scale = np.max(abs(spectrum), axis=-1)
    return float(np.min(spectrum[..., 0] / np.maximum(scale, np.finfo(float).tiny)))


def identities(operator, ns, me, shear, collisions, vcor):
    """Yield the largest error of each identity over both geometries and all field models.

    The numerical losses have fixed strengths, so the damping of ``operator`` is not used.
    """
    rng = np.random.default_rng(413)
    errors = {}
    closure = spatial = 1.0
    perpendicular = GXHyperviscosity(rmaj=3.0)

    def record(name, value):
        # np.maximum keeps nonfinite values
        errors[name] = np.maximum(errors.get(name, 0.0), float(abs(value)))

    def difference(x, y):
        return np.sqrt(
            sum(np.linalg.norm(a - b) ** 2 for a, b in zip(x, y, strict=True))
            / abs(linked.inner(x, x))
        )

    for model in ("circ", "miller"):
        g = linked.geometry(ns, 10, 6, model, shear)
        for fields in ("adiabatic", "ES", "A", "B", "AB"):
            p = linked.parameters(fields, me, vcor, collisions=collisions)
            op = Nodal(
                g,
                p,
                closure=closure,
                spatial=spatial,
                perpendicular=perpendicular,
                constrain_origin=True,
            )

            x, y = linked.sample(op, rng), linked.sample(op, rng)
            dual = op.dual(x)
            stage = op.stage(x)
            terms, powers = stage.rates, stage.powers
            for key in op.losses:
                record("inactive_" + key, not powers[key] > 0)
            if collisions:
                for table in op.tables:
                    record("collision_table_gain", np.minimum(0.0, minimum_work(table.dense())))
            for key, term in terms.items():
                norm = sum(np.sum(abs(a * b)) for a, b in zip(dual, term, strict=True))
                residual = abs(linked.inner(dual, term).real + powers.get(key, 0.0))
                record(key + "_work", residual / max(norm, np.finfo(float).tiny))
                if key == "collisions":
                    record("collision_gain", np.minimum(0.0, powers[key] / norm))
            record(
                "reciprocity",
                abs(linked.inner(dual, y) - linked.inner(x, op.dual(y)))
                / np.sqrt(abs(linked.inner(dual, x) * linked.inner(op.dual(y), y))),
            )
            rate = op.rhs(x)
            record(
                "total_work",
                abs(linked.inner(dual, rate).real + sum(powers.values()))
                / sum(map(abs, powers.values())),
            )
            record("projection", difference(rate, op.project(rate)))
            for degree in (0, 1):
                centres, faces = [], []
                for chain in op.chains:
                    a = chain.grid
                    power = 0 if a.closed else degree
                    u, v = (a.x / a.n) ** power, (a.y / a.n) ** power
                    record("mirror_moments", np.max(abs(a.shift(u) - v)))
                    record("mirror_moments", np.max(abs(a.shift_t(a.wf * v) / a.wc - u)))
                    centres.append(np.broadcast_to(u, chain.index[0][1].shape))
                    faces.append(np.broadcast_to(v, chain.index[1][1].shape))
                u = op.scatter(centres, 0, shape=())
                v = op.scatter(faces, 1, shape=())
                record("interpolation_moments", np.max(abs(op.to_faces(u) - v)))
                record("interpolation_moments", np.max(abs(op.to_centres(v) - u)))
            for e, o in (x, rate):
                record("face_continuity", linked.face_jump(op, o))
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
                    record("current", np.max(abs(j)) / abs(current).sum())
                record("charge", np.max(abs(rho)) / abs(charge).sum())
            weak, _ = op.stream((jnp.ones_like(x[0]), stage.z[1]))
            for chain, (even, odd) in zip(op.chains, weak, strict=True):
                a = chain.grid
                result = a.check()
                record("rank", result["rank"] - (len(a.x) - 1))
                record("rank", result["divergence_rank"] - (a.n - int(a.closed)))
                record("rank", len(a.y) - (a.n + int(not a.closed)))
                record("summation_by_parts", result["balance"])
                record("summation_by_parts", result["moments"])
                if not a.closed:
                    continue
                o = chain.gather(stage.z[1], 1)
                lines = (x.swapaxes(0, 1) for x in (o, even, odd))
                for u, v, w in zip(*lines, strict=True):
                    record("equilibrium", np.max(abs(w)) / np.max(abs(chain.current)))
                    expected = a.qt((chain.current[:, 0] * u).sum(axis=0))
                    record(
                        "line_continuity",
                        np.max(abs(v.sum(axis=0) - expected)) / np.sum(abs(v)),
                    )
    for name, error in errors.items():
        yield observed(name, error)
