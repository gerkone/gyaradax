"""Closed-boundary collision spike using a Galerkin form on clipped velocity panels."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import block_diag, coo_matrix, diags
from scipy.special import erf

from collisions_spike import emit, pair_coefficients, uncut
from prod import TMP, Prod, setup


@lru_cache(maxsize=64)
def quadrature(v_tuple, r_tuple, edge_factor):
    """Integrate over the intersection of the velocity box and each nodal panel."""
    v, r = np.asarray(v_tuple), np.asarray(r_tuple)
    dv, dr = v[1] - v[0], r[1] - r[0]
    vmax, rmax = v[-1] + dv / 2, r[-1] + dr / 2
    roots, weights = np.polynomial.legendre.leggauss(3)
    v_bounds = np.r_[-vmax, v, vmax]
    r_bounds = np.r_[0, r, rmax]
    if edge_factor > 0:
        crossings = np.sqrt(np.maximum(0, vmax**2 - v**2) / edge_factor)
        r_bounds = np.unique(np.r_[r_bounds, crossings[crossings < rmax],
                                   min(rmax, vmax / np.sqrt(edge_factor))])
    va, ra = np.meshgrid(v_bounds[:-1], r_bounds[:-1], indexing="ij")
    vb, rb = np.meshgrid(v_bounds[1:], r_bounds[1:], indexing="ij")
    va, vb, ra, rb = (a.reshape(-1, 1, 1) for a in (va, vb, ra, rb))
    rr = (ra + rb) / 2 + (rb - ra) / 2 * roots[:, None]
    edge = np.sqrt(np.maximum(0, vmax**2 - edge_factor * rr**2))
    lower, upper = np.maximum(va, -edge), np.minimum(vb, edge)
    width = np.maximum(0, upper - lower)
    vv = (lower + upper) / 2 + width / 2 * roots
    ww = width * (rb - ra) / 4 * weights[:, None] * weights
    keep = ww.sum(axis=(1, 2)) > 0
    ii = np.clip(np.searchsorted(v, (va[keep, 0, 0] + vb[keep, 0, 0]) / 2) - 1, 0, len(v) - 2)
    jj = np.clip(np.searchsorted(r, (ra[keep, 0, 0] + rb[keep, 0, 0]) / 2) - 1, 0, len(r) - 2)
    vv, rr, ww = vv[keep], np.broadcast_to(rr, vv.shape)[keep], ww[keep]
    xi = (vv - v[ii, None, None]) / dv
    eta = (rr - r[jj, None, None]) / dr
    dv_shape = np.stack((eta - 1, 1 - eta, -eta, eta), axis=-1) / dv
    dr_shape = np.stack((xi - 1, -xi, 1 - xi, xi), axis=-1) / dr
    corners = np.stack((ii * len(r) + jj, (ii + 1) * len(r) + jj,
                        ii * len(r) + jj + 1, (ii + 1) * len(r) + jj + 1), axis=-1)
    return vv, rr, ww, dv_shape, dr_shape, corners


def extend_to_panel_nodes(active):
    """Extrapolate missing panel values from the two closest retained nodes in that row."""
    nv, nm = active.shape
    index = np.full((nv, nm), -1, dtype=int)
    index[active] = np.arange(active.sum())
    rows, cols, values = [], [], []
    for j in range(nm):
        retained = np.flatnonzero(active[:, j])
        if len(retained) < 2:
            raise ValueError("collision quadrature needs two retained nodes per mu row")
        for i in range(nv):
            row = i * nm + j
            if active[i, j]:
                rows.append(row)
                cols.append(index[i, j])
                values.append(1)
            else:
                lo, hi = retained[:2] if i < retained[0] else retained[-2:]
                fraction = (i - lo) / (hi - lo)
                rows.extend((row, row))
                cols.extend((index[lo, j], index[hi, j]))
                values.extend((1 - fraction, fraction))
    return coo_matrix((values, (rows, cols)), shape=(nv * nm, active.sum())).tocsr()


def diffusion(speed, rate, speed_ratio):
    """Evaluate the GKW tensor eigenvalues, using the small-argument series."""
    x = speed * speed_ratio
    safe = np.maximum(x, 1e-100)
    series = 2 / np.sqrt(np.pi) * x * (2 / 3 + x**2 * (-2 / 5 + x**2 * (1 / 7 - x**2 / 27)))
    ratio = np.where(x < 0.03, series, (erf(x) - 2 / np.sqrt(np.pi) * x * np.exp(-x**2)) / safe**2)
    pitch = rate * (2 * erf(x) - ratio) / (4 * speed)
    radial = rate * ratio / (2 * speed)
    if min(pitch.min(), radial.min()) < 0:
        raise ValueError("negative diffusion in GKW coefficients")
    return pitch, radial


def stiffness(v, mu, magnetic, minimum, active, coeff, ratio):
    """Return a positive weak matrix in the pair-equilibrium variable."""
    rc = np.sqrt(2 * magnetic * mu)
    vp, r, weight, dv, dr, nodes = quadrature(tuple(v), tuple(rc), 1 - minimum / magnetic)
    speed = np.sqrt(vp**2 + r**2)
    pitch, radial = diffusion(speed, coeff[0], coeff[2])
    tangential_gradient = (r[..., None] * dv - vp[..., None] * dr) / speed[..., None]
    radial_gradient = (vp[..., None] * dv + r[..., None] * dr) / speed[..., None]
    weight = weight * (2 * np.pi * r / magnetic) * coeff[1] * np.exp(-ratio * speed**2)
    tensor = np.einsum("pqk,pqki,pqkj->pij", weight * pitch, tangential_gradient, tangential_gradient)
    tensor += np.einsum("pqk,pqki,pqkj->pij", weight * radial, radial_gradient, radial_gradient)
    n = len(v) * len(mu)
    rows = np.broadcast_to(nodes[:, :, None], tensor.shape).ravel()
    cols = np.broadcast_to(nodes[:, None, :], tensor.shape).ravel()
    full = coo_matrix((tensor.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    extension = extend_to_panel_nodes(active)
    return extension.T @ full @ extension


def moment_project(d, mass, v, energy):
    """Project the self-collision rate and its adjoint off momentum and energy."""
    moments = np.stack((v, energy - np.average(energy, weights=mass)), axis=1)
    dual = mass[:, None] * moments
    p = np.eye(len(v)) - moments @ np.linalg.solve(moments.T @ dual, dual.T)
    return p.T @ d @ p


def local_operators(v, mu, b, bmin, weight, active, coeff, target, temperatures, correct):
    vp = np.broadcast_to(v[:, None], active.shape)[active]
    energy = (v[:, None] ** 2 + 2 * b * mu)[active]
    fm = np.exp(-energy)
    mass = weight * fm
    self_d = stiffness(v, mu, b, bmin, active, coeff[target], 1).toarray()
    if correct:
        self_d = moment_project(self_d, mass, vp, energy)
    ratio = temperatures[target] / temperatures[1 - target]
    pair_d = stiffness(v, mu, b, bmin, active, coeff[1 - target], ratio).toarray()
    return self_d, pair_d * np.exp((ratio - 1) * energy)[None, :], mass, vp, energy


def diagnostic_matrix(d, mass, v, energy):
    rate = d / np.sqrt(mass[:, None] * mass[None, :])
    scale = np.linalg.norm(rate, np.inf)
    sym = (rate + rate.T) / 2
    lo = eigvalsh(sym, subset_by_index=[0, 0])[0]
    return dict(density=float(np.linalg.norm(d.sum(axis=0)) / np.linalg.norm(d)),
                equilibrium=float(np.linalg.norm(d.sum(axis=1)) / np.linalg.norm(d)),
                growth_rel=float(-lo / scale),
                momentum=float(np.linalg.norm(v @ d) / (np.linalg.norm(v) * np.linalg.norm(d))),
                energy=float(np.linalg.norm(energy @ d) / (np.linalg.norm(energy) * np.linalg.norm(d))))


def case_coefficients(params, target, temperatures):
    return [pair_coefficients(params, target, background, temperatures) for background in range(2)]


def local_checks(prod):
    mu, dv, wmu = (np.asarray(prod.geom[key]) for key in ("mugr", "intvp", "intmu"))
    prm = replace(prod.params, coll_freq_override=True, coll_freq=0.1)
    active = np.stack([blk["act"] for blk in prod.blocks]).reshape(2, len(mu), prod.ns, prod.nv)
    theta = np.stack([blk["theta"] for blk in prod.blocks]).reshape(active.shape)
    for label, temperatures, correct in (
        ("equal_uncorrected", np.ones(2), False),
        ("equal_corrected", np.ones(2), True),
        ("unequal_corrected", TMP, True),
    ):
        for target in range(2):
            coeff = case_coefficients(prm, target, temperatures)
            results = {"self": [], "pair": [], "total": []}
            for i, b in enumerate(prod.B):
                mask = active[target, :, i].T
                weight = (dv[:, None] * wmu * theta[target, :, i].T)[mask]
                ds, dp, mass, v, energy = local_operators(prod.v, mu, b, prod.B.min(), weight,
                                                          mask, coeff, target, temperatures, correct)
                for key, matrix in zip(results, (ds, dp, ds + dp)):
                    results[key].append(diagnostic_matrix(matrix, mass, v, energy))
            for operator, rows in results.items():
                metrics = {key: max(row[key] for row in rows) for key in rows[0]}
                if metrics["density"] > 5e-13:
                    raise AssertionError(metrics)
                if (label.startswith("equal") or operator == "self") and (
                    metrics["equilibrium"] > 5e-13 or metrics["growth_rel"] > 5e-13
                ):
                    raise AssertionError(metrics)
                if correct and operator == "self" and max(metrics["momentum"], metrics["energy"]) > 5e-13:
                    raise AssertionError(metrics)
                emit(case=label, target=target, operator=operator, **metrics)



def collision_matrix(prod, temperatures, include_pairs):
    mu = np.asarray(prod.geom["mugr"])
    j = 1 / np.abs(np.asarray(prod.geom["ffun"]))
    prm = replace(prod.params, coll_freq_override=True, coll_freq=0.1)
    ids = np.arange(len(prod.Mw)).reshape(2, len(mu), prod.ns, prod.nv)
    pieces, indices = [], []
    for species in range(2):
        coeff = case_coefficients(prm, species, temperatures)
        for i, b in enumerate(prod.B):
            labels = ids[species, :, i].T
            mask = prod.act[labels]
            labels = labels[mask]
            energy = (prod.v[:, None] ** 2 + 2 * b * mu)[mask]
            scale = temperatures[species] * prod.N[i] * j[i]
            weight = prod.Mw[labels] * np.exp(energy) / scale
            ds, dp, mass, _, _ = local_operators(prod.v, mu, b, prod.B.min(), weight,
                                                  mask, coeff, species, temperatures, True)
            np.testing.assert_allclose(mass * scale, prod.Mw[labels], rtol=2e-15)
            pieces.append(scale * (ds + dp if include_pairs else ds))
            indices.extend(labels)
    packed = block_diag(pieces, format="coo")
    inds = np.array(indices)
    return coo_matrix((packed.data, (inds[packed.row], inds[packed.col])),
                      shape=prod.Kx.shape).tocsr()


class Coupled:
    def __init__(self, p, d, beta):
        self.p, self.d, self.beta = p, d, beta
        self.cells = np.tile(np.repeat(np.arange(p.ns), p.nv), len(p.blocks))
        self.zeta = np.repeat([2 * blk["mu"] for blk in p.blocks], p.ns * p.nv) * p.act
        self.mz = p.Mw * self.zeta
        self.kappa = beta / (1 + beta * self.sum_cells(self.zeta * self.mz))
        self.u = np.array([self.h_inverse(p.Minv * row) for row in p.Q.toarray()]).T
        self.qu = np.diag(p.Q @ self.u)
        metric_u = self.metric_factors(self.u)
        g = p.G[:, p.act] / np.sqrt(p.Mw[p.act])
        gram = g @ g.T
        gram[:p.ns, :p.ns] = p.Q @ self.u
        self.gram_inverse = np.linalg.pinv(gram, rcond=1e-13)
        self.metric_u = metric_u

    def sum_cells(self, x):
        return np.bincount(self.cells, weights=x, minlength=self.p.ns)

    def h(self, x):
        return x - self.zeta * (self.kappa * self.sum_cells(self.mz * x))[self.cells]

    def h_inverse(self, x):
        return x + self.beta * self.zeta * self.sum_cells(self.mz * x)[self.cells]

    def h_inverse_transpose(self, x):
        return x + self.beta * self.mz * self.sum_cells(self.zeta * x)[self.cells]

    def metric_factors(self, u):
        p = self.p
        current = p.Minv[:, None] * p.G[p.ns:].T
        return np.column_stack((u, current))

    def project(self, x):
        p = self.p
        return x * p.act - self.metric_u @ (self.gram_inverse @ (p.G @ x))

    def rhs(self, x):
        p = self.p
        charge = (p.Q @ x) / self.qu
        dx = self.d @ (x - self.u @ charge)
        pt_dx = dx - p.Q.T @ ((self.u.T @ dx) / self.qu)
        rhs = p.Kx @ self.h(x) - self.h_inverse_transpose(pt_dx)
        current_rate = p.A @ (p.Minv * rhs)
        field = current_rate / p.sigma if p.model == "em" else p.S @ (p.Epinv @ (p.S.T @ current_rate))
        return p.Minv * (rhs + p.Fa @ field)

    def energy(self, x):
        return x @ (self.p.Mw * self.h(x)) / 2

    def step_bound(self):
        p = self.p
        root = diags(np.sqrt(p.Minv))
        orbit = float(np.asarray(abs(root @ p.Kx @ root).sum(axis=1)).max())
        collision = float(np.asarray(abs(root @ self.d @ root).sum(axis=1)).max())
        hmin = 1 - np.max(self.kappa * self.sum_cells(self.zeta * self.mz))
        return orbit, collision / hmin


def coupled_check(scheme, ns, model, bpar, temperatures, include_pairs):
    p = Prod(scheme, ns, model=model, merge="half", temperatures=temperatures)
    d = collision_matrix(p, temperatures, include_pairs)
    zeta = np.repeat([2 * blk["mu"] for blk in p.blocks], p.ns * p.nv)
    cells = np.tile(np.repeat(np.arange(ns), p.nv), len(p.blocks))
    pressure_norm = np.bincount(cells, weights=p.Mw * zeta**2)
    beta = 3 / pressure_norm.max() if bpar else 0
    c = Coupled(p, d, beta)
    rng = np.random.default_rng(42)
    invariance = energy_error = charge = 0.0
    for _ in range(8):
        x = c.project(rng.normal(size=len(p.Mw)))
        dx = c.rhs(x)
        invariance = max(invariance, np.max(abs(p.G @ dx)) / (np.linalg.norm(p.G, np.inf) * np.max(abs(dx))))
        loss = x @ (d @ x)
        rate = (p.Mw * c.h(x)) @ dx
        energy_error = max(energy_error, abs(rate + loss) / abs(loss))
        collisional_rhs = c.h_inverse_transpose(d @ x - p.Q.T @ ((c.u.T @ (d @ x)) / c.qu))
        charge = max(charge, np.max(abs(p.Q @ (p.Minv * collisional_rhs))) /
                     (np.linalg.norm(p.Q.toarray(), np.inf) * np.max(abs(p.Minv * collisional_rhs))))
    orbit, collision = c.step_bound()
    dt = 0.9 / (orbit + collision)
    x = c.project(rng.normal(size=len(p.Mw)))
    initial = energy = c.energy(x)
    drift = increase = 0.0
    for _ in range(200):
        k1 = c.rhs(x)
        k2 = c.rhs(x + dt * k1 / 2)
        k3 = c.rhs(x + dt * k2 / 2)
        k4 = c.rhs(x + dt * k3)
        x = c.project(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        next_energy = c.energy(x)
        increase = max(increase, (next_energy - energy) / initial)
        energy = next_energy
        drift = max(drift, np.max(abs(p.G @ x)) / (np.linalg.norm(p.G, np.inf) * np.max(abs(x))))
    if max(invariance, energy_error, charge, drift, increase) > 5e-12:
        raise AssertionError((invariance, energy_error, charge, drift, increase))
    emit(scheme=scheme, model=model, bpar=bpar, max_kappa_s=float(np.max(c.kappa * pressure_norm)),
         full_equal_temperature_pairs=include_pairs,
         invariance=invariance, charge=charge, energy_error=energy_error, drift=drift,
         largest_energy_increase=increase, energy_ratio=energy / initial,
         test_dt=dt, orbit_norm_bound=orbit, collision_norm_bound=collision)


def unequal_witness():
    """Find a charge/current-neutral state with growing energy in the full model."""
    p = Prod("sbp_4_2", 19, merge="half")
    d = collision_matrix(p, TMP, True)
    c = Coupled(p, d, 0)
    n = len(p.Mw) // 2
    cell = int(np.argmax(p.B))
    x0 = (p.act & (c.cells == cell)).astype(float)
    q0 = p.Q @ x0
    charges = p.Q @ np.r_[x0[:n], np.zeros(n)]
    x0[n:] *= -charges[cell] / (q0[cell] - charges[cell])
    x0 = c.project(x0)
    # D has constant species modes as left nulls. Its right action gives a direction
    # with a nonzero energy cross term against the balanced density perturbation.
    direction = c.project(p.Minv * (d @ x0))
    direction *= np.sqrt(c.energy(x0) / c.energy(direction))
    base = x0 @ (d @ x0)
    cross = x0 @ (d @ direction) + direction @ (d @ x0)
    curvature = direction @ (d @ direction)
    magnitude = min(0.1, abs(cross) / (2 * abs(curvature)))
    x = x0 - np.copysign(magnitude, cross) * direction
    rate = (p.Mw * x) @ c.rhs(x)
    if rate <= 0 or np.max(abs(p.G @ x)) > 1e-12:
        raise AssertionError((rate, np.max(abs(p.G @ x))))
    emit(case="unequal_constrained_positive_witness", initial_energy_rate=rate,
         energy_rate_over_energy=rate / c.energy(x), constraint=float(np.max(abs(p.G @ x))),
         balanced_density_loss=base)


def comparison():
    """Check rectangular interior consistency and cutoff sensitivity of the closed operator."""
    for eps, nv, nm, cutoff in (
        (1e-6, 32, 12, 3.0), (1e-6, 64, 24, 3.0), (1e-6, 128, 48, 3.0),
        (0.19, 32, 12, 3.0), (0.19, 64, 24, 3.0), (0.19, 48, 18, 4.5),
        (0.19, 96, 36, 4.5),
    ):
        geom, params = setup("sbp_4_2", 19, eps, nv, nm, cutoff)
        params = replace(params, coll_freq_override=True, coll_freq=0.1)
        v, mu, bfield, dv, wm = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn", "intvp", "intmu"))
        i = int(np.argmax(bfield))
        b = bfield[i]
        energy = v[:, None] ** 2 + 2 * b * mu
        fm = np.exp(-energy)
        coeff = pair_coefficients(params, 0, 0, TMP)
        if eps < 1e-5:
            theta = np.ones_like(fm)
        else:
            theta = np.stack([
                Prod.energy_box(dv * v * np.exp(-v[None, :]**2 - 2 * m * bfield[:, None]),
                                m, dv[0], v, bfield, "half")[i]
                for m in mu
            ], axis=1)
        mask = theta > 0
        # Integrate the same smooth, spatially local perturbation on each domain.
        x = (v[:, None] + 0.4 * (v[:, None]**2 - 2 * b * mu)) * np.exp(-energy / 4)
        weight = (dv[:, None] * wm * fm * theta)[mask]
        matrix = stiffness(v, mu, b, b if eps < 1e-5 else bfield.min(), mask, coeff, 1)
        rate = -(matrix @ x[mask]) / weight
        result = dict(eps=eps, nv=nv, nmu=nm, cutoff=cutoff,
                      damping_rayleigh=float(-np.dot(x[mask] * weight, rate) / np.dot(x[mask] * weight, x[mask])))
        if eps < 1e-5:
            legacy = (uncut(geom, coeff, (True, True, True))[i] @ (fm * x).ravel() / fm.ravel())[mask.ravel()]
            interior = ((abs(v[:, None]) < 1.8) & (np.sqrt(2 * b * mu) < 1.8)
                        & (np.sqrt(2 * b * mu) > 0.3))[mask]
            result["interior_rel_difference"] = float(
                np.linalg.norm(np.sqrt(weight[interior]) * (rate - legacy)[interior])
                / np.linalg.norm(np.sqrt(weight[interior]) * legacy[interior])
            )
        emit(**result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("local", "coupled", "compare"))
    args = parser.parse_args()
    if args.mode == "local":
        local_checks(Prod("sbp_4_2", 19, merge="half"))
    elif args.mode == "compare":
        comparison()
    else:
        for scheme in ("sbp_4_1", "sbp_4_2"):
            for ns, model, bpar in ((19, "es", False), (18, "em", False), (18, "em", True)):
                coupled_check(scheme, ns, model, bpar, np.ones(2), True)
        coupled_check("sbp_4_2", 19, "es", False, TMP, False)
        unequal_witness()
