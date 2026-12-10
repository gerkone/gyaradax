"""Corner-quadrature collisions on the constrained origin.

D = sum_j sum_quadrants (m_j F_eq,j / 4) g^T T_j g, with g the two-point corner gradient
of x = f/F_eq in (v_par, r = sqrt(2 mu B)); a missing neighbour (axis, box face, merged
or cut-off node, mu cutoff) contributes a zero component. m_j is the orbit mass divided
by F_M, so the stiffness weights are the orbit mass. Collisions act on h = H x:
M dx/dt = -D H x. Unequal-temperature pairs use D_ab diag(F_M/F_ab).
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python corner_collisions.py {local,coupled,accuracy}
"""

from dataclasses import replace

import os
import numpy as np
from scipy.sparse import coo_matrix, diags, block_diag

from collisions_spike import emit, uncut
from cut_collisions import Coupled, case_coefficients, diffusion, moment_project
from cut_collisions import stiffness as weak_stiffness
from prod import TMP, Prod, setup


def corner_stiffness(v, r, weight, active, coeff, ratio):
    """Symmetric PSD stiffness in the pair-equilibrium variable; weight is (nv, nr), mass / F_M."""
    nv, nr = active.shape
    dv, dr = v[1] - v[0], r[1] - r[0]
    n = int(active.sum())
    idx = -np.ones((nv, nr), int)
    idx[active] = np.arange(n)
    V, R = np.meshgrid(v, r, indexing="ij")
    s = np.sqrt(V**2 + R**2)
    pitch, radial = diffusion(s, coeff[0], coeff[2])
    nvec, tvec = (V / s, R / s), (R / s, -V / s)
    T = [[coeff[1] * (pitch * tvec[a] * tvec[b] + radial * nvec[a] * nvec[b]) for b in range(2)] for a in range(2)]
    w = weight * np.exp(-ratio * s**2) / 4
    ii, kk = np.nonzero(active)
    me = idx[ii, kk]
    D = coo_matrix((n, n)).tocsr()
    for sv in (-1, 1):
        for sr in (-1, 1):
            grads = []
            for (di, dk, h) in ((sv, 0, dv), (0, sr, dr)):
                ni, nk = ii + di, kk + dk
                ok = (ni >= 0) & (ni < nv) & (nk >= 0) & (nk < nr)
                ok[ok] &= active[ni[ok], nk[ok]]
                rows = np.r_[np.flatnonzero(ok), np.flatnonzero(ok)]
                cols = np.r_[me[ok], idx[ni[ok], nk[ok]]]
                sgn = (di + dk) / h
                vals = np.r_[-sgn * np.ones(ok.sum()), sgn * np.ones(ok.sum())]
                grads.append(coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr())
            for a in range(2):
                for b in range(2):
                    D = D + grads[a].T @ diags(w[ii, kk] * T[a][b][ii, kk]) @ grads[b]
    return D


def local_operators(v, mu, b, weight2d, active, coeff, target, temperatures, correct):
    r = np.sqrt(2 * b * mu)
    vp = np.broadcast_to(v[:, None], active.shape)[active]
    energy = (v[:, None] ** 2 + 2 * b * mu)[active]
    mass = weight2d[active] * np.exp(-energy)
    self_d = corner_stiffness(v, r, weight2d, active, coeff[target], 1).toarray()
    if correct:
        self_d = moment_project(self_d, mass, vp, energy)
    ratio = temperatures[target] / temperatures[1 - target]
    pair_d = corner_stiffness(v, r, weight2d, active, coeff[1 - target], ratio).toarray()
    return self_d, pair_d * np.exp((ratio - 1) * energy)[None, :], mass, vp, energy


def cell_blocks(p, temperatures, correct=True):
    """Yield (species, cell, labels, self, pair, mass, v, energy) with mass in local units."""
    mu = np.asarray(p.geom["mugr"])
    prm = replace(p.params, coll_freq_override=True, coll_freq=0.1)
    ids = np.arange(len(p.Mw)).reshape(2, len(mu), p.ns, p.nv)
    j = 1 / np.abs(np.asarray(p.geom["ffun"]))
    for species in range(2):
        coeff = case_coefficients(prm, species, temperatures)
        for i, b in enumerate(p.B):
            labels2d = ids[species, :, i].T
            mask = p.act[labels2d]
            scale = temperatures[species] * p.N[i] * j[i]
            energy2d = p.v[:, None] ** 2 + 2 * b * mu
            weight2d = np.where(mask, p.Mw[labels2d] * np.exp(energy2d) / scale, 0.0)
            ds, dp, mass, vp, en = local_operators(p.v, mu, b, weight2d, mask, coeff, species, temperatures, correct)
            np.testing.assert_allclose(mass * scale, p.Mw[labels2d[mask]], rtol=1e-13)
            yield species, i, labels2d[mask], ds, dp, mass, vp, en, scale


def collision_matrix(p, temperatures, include_pairs, correct=True):
    pieces, indices = [], []
    for species, i, labels, ds, dp, mass, vp, en, scale in cell_blocks(p, temperatures, correct):
        pieces.append(scale * (ds + dp if include_pairs else ds))
        indices.extend(labels)
    packed = block_diag(pieces, format="coo")
    inds = np.array(indices)
    return coo_matrix((packed.data, (inds[packed.row], inds[packed.col])), shape=p.Kx.shape).tocsr()


def local_checks():
    p = Prod("sbp_4_2", 19, merge="half")
    for label, temps, correct in (("equal_uncorrected", np.ones(2), False), ("equal_corrected", np.ones(2), True),
                                  ("unequal_corrected", TMP, True)):
        rows = {}
        for species, i, labels, ds, dp, mass, vp, en, scale in cell_blocks(p, temps, correct):
            for name, d in (("self", ds), ("pair", dp), ("total", ds + dp)):
                s = 1 / np.sqrt(mass)
                rate = d * s[:, None] * s[None, :]
                sym = (rate + rate.T) / 2
                ev = np.linalg.eigvalsh(sym)
                nrm = np.abs(d).max()
                row = dict(density=np.abs(d.sum(0)).max() / nrm, equilibrium=np.abs(d.sum(1)).max() / nrm,
                           growth_rel=max(0.0, -ev.min()) / ev.max(), asym=np.abs(d - d.T).max() / nrm,
                           momentum=np.abs(vp @ d).max() / (np.abs(vp).max() * nrm),
                           energy=np.abs((en - np.average(en, weights=mass)) @ d).max() / (en.max() * nrm),
                           radius=np.abs(np.linalg.eigvals(d / mass[:, None])).max())
                key = (species, name)
                rows[key] = {k: max(rows.get(key, {}).get(k, 0.0), v) for k, v in row.items()}
        for (species, name), m in rows.items():
            emit(case=label, species=species, operator=name, **{k: float(v) for k, v in m.items()})


class CoupledH(Coupled):
    """Constrained origin with collisions acting on h."""

    def rhs(self, x):
        p = self.p
        h = self.h(x)
        rhs = p.Kx @ h - self.d @ h
        current_rate = p.A @ (p.Minv * rhs)
        field = current_rate / p.sigma if p.model == "em" else p.S @ (p.Epinv @ (p.S.T @ current_rate))
        return p.Minv * (rhs + p.Fa @ field)

    def collision_norm(self, iters=80, seed=3):
        p, rng = self.p, np.random.default_rng(seed)
        root = np.sqrt(p.Minv)
        y = rng.normal(size=len(p.Mw)) * p.act
        for _ in range(iters):
            z = root * (self.d @ self.h(root * y))
            lam = np.linalg.norm(z) / np.linalg.norm(y)
            y = z / np.linalg.norm(z)
        return lam


def coupled_check(scheme, ns, model, bpar, temperatures, include_pairs):
    p = Prod(scheme, ns, model=model, merge="half", temperatures=temperatures)
    d = collision_matrix(p, temperatures, include_pairs)
    zeta = np.repeat([2 * blk["mu"] for blk in p.blocks], p.ns * p.nv)
    cells = np.tile(np.repeat(np.arange(ns), p.nv), len(p.blocks))
    pressure = np.bincount(cells, weights=p.Mw * zeta**2)
    beta = 3 / pressure.max() if bpar else 0
    c = CoupledH(p, d, beta)
    Q = p.Q.toarray() if hasattr(p.Q, "toarray") else p.Q
    rng = np.random.default_rng(42)
    inv = err = charge = 0.0
    for _ in range(8):
        x = c.project(rng.normal(size=len(p.Mw)))
        dx = c.rhs(x)
        inv = max(inv, np.abs(p.G @ dx).max() / (np.linalg.norm(p.G, np.inf) * np.abs(dx).max()))
        h = c.h(x)
        loss = h @ (d @ h)
        err = max(err, abs((p.Mw * h) @ dx + loss) / abs(loss))
        coll = p.Minv * (-(d @ h))
        charge = max(charge, np.abs(Q @ coll).max() / (np.abs(Q).max() * np.abs(coll).max()))
    orbit = float(np.asarray(abs(diags(np.sqrt(p.Minv)) @ p.Kx @ diags(np.sqrt(p.Minv))).sum(axis=1)).max())
    coll_norm = c.collision_norm()
    dt = 0.9 * 2.5 / (orbit + coll_norm)
    x = c.project(rng.normal(size=len(p.Mw)))
    e0 = e = c.energy(x)
    drift = up = 0.0
    for _ in range(200):
        k1 = c.rhs(x); k2 = c.rhs(x + dt * k1 / 2); k3 = c.rhs(x + dt * k2 / 2); k4 = c.rhs(x + dt * k3)
        x = c.project(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        en = c.energy(x)
        up = max(up, (en - e) / e0); e = en
        drift = max(drift, np.abs(p.G @ x).max() / (np.linalg.norm(p.G, np.inf) * np.abs(x).max()))
    emit(scheme=scheme, model=model, bpar=bpar, temperatures="equal" if temperatures[0] == temperatures[1] else "benchmark",
         pairs=include_pairs, max_kappa_s=float(np.max(c.kappa * pressure)), invariance=inv, charge=charge,
         energy_error=err, drift=drift, largest_energy_increase=up, energy_ratio=e / e0, dt=dt,
         orbit_bound=orbit, collision_norm=coll_norm)


def unequal_bound():
    """Upper bound (per cell symmetric part) and a constrained witness for the full unequal model."""
    p = Prod("sbp_4_2", 19, merge="half")
    worst = {0: 0.0, 1: 0.0}
    for species, i, labels, ds, dp, mass, vp, en, scale in cell_blocks(p, TMP, True):
        s = 1 / np.sqrt(mass)
        rate = (ds + dp) * s[:, None] * s[None, :]
        ev = np.linalg.eigvalsh((rate + rate.T) / 2)
        worst[species] = max(worst[species], -ev.min())
    d = collision_matrix(p, TMP, True)
    c = CoupledH(p, d, 0)
    rng = np.random.default_rng(7)
    best = -np.inf
    # power iteration on the projected symmetric growth operator restricted to the constraint set
    root = np.sqrt(p.Mw)
    y = c.project(rng.normal(size=len(p.Mw)))
    shift = 2 * c.collision_norm()
    for _ in range(300):
        z = c.project(p.Minv * (-(d + d.T) / 2 @ y) + shift * y)
        best = (y * p.Mw) @ z / ((y * p.Mw) @ y) - shift
        y = z / np.sqrt((z * p.Mw) @ z)
    emit(case="unequal_growth", per_cell_bound_ions=worst[0], per_cell_bound_electrons=worst[1],
         constrained_rayleigh_estimate=float(best), constraint=float(np.abs(p.G @ y).max()))


def accuracy():
    """Analytic Legendre modes on the benchmark cut box: corner vs weak vs GKW, interior and axis."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from axis_test import analytic
    p = Prod("sbp_4_2", 19, merge="half")
    mu, prm = np.asarray(p.geom["mugr"]), replace(p.params, coll_freq_override=True, coll_freq=0.1)
    coeff = case_coefficients(prm, 0, TMP)[0]
    ids = np.arange(len(p.Mw)).reshape(2, len(mu), p.ns, p.nv)
    j = 1 / np.abs(np.asarray(p.geom["ffun"]))
    for name, i in (("Bmax", int(np.argmax(p.B))), ("Bmin", int(np.argmin(p.B)))):
        b = p.B[i]
        labels2d = ids[0, :, i].T
        mask = p.act[labels2d]
        energy2d = p.v[:, None] ** 2 + 2 * b * mu
        weight2d = np.where(mask, p.Mw[labels2d] * np.exp(energy2d) / (TMP[0] * p.N[i] * j[i]), 0.0)
        r = np.sqrt(2 * b * mu)
        V, R = np.meshgrid(p.v, r, indexing="ij")
        fm = np.exp(-energy2d)
        mass = (weight2d * fm)[mask]
        C = corner_stiffness(p.v, r, weight2d, mask, coeff, 1)
        W = weak_stiffness(p.v, mu, b, p.B.min(), mask, coeff, 1)
        out = dict(cell=name)
        for l in (0, 1, 2):
            exact, x = analytic(l, V, R, coeff)
            for op, S in (("corner", C), ("weak", W)):
                num = np.zeros_like(x); num[mask] = -(S @ x[mask]) / mass
                for reg, sel in (("axis", R < 0.3), ("interior", (R >= 0.3) & (R < 1.8))):
                    sel = sel & (abs(V) < 1.8) & mask
                    ww = np.sqrt((weight2d * fm)[sel])
                    out[f"l{l}_{reg}_{op}"] = float(np.linalg.norm(ww * (num - exact)[sel]) / np.linalg.norm(ww * exact[sel]))
        emit(**out)


if __name__ == "__main__":
    import argparse
    mode = argparse.ArgumentParser().add_argument("mode", choices=("local", "coupled", "accuracy")) and None
    import sys
    mode = sys.argv[1]
    if mode == "local":
        local_checks()
    elif mode == "accuracy":
        accuracy()
    else:
        for scheme in ("sbp_4_1", "sbp_4_2"):
            for ns, model, bpar in ((19, "es", False), (18, "em", False), (18, "em", True)):
                coupled_check(scheme, ns, model, bpar, np.ones(2), True)
        coupled_check("sbp_4_2", 19, "es", False, TMP, False)
        coupled_check("sbp_4_2", 18, "em", True, TMP, False)
        unequal_bound()
