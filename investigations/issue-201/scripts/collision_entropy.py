"""Velocity-local entropy-form collision experiment. Run from repository root with
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python <script>
"""

import csv
import sys
from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.special import erf

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.collisions import (
    _D_thth,
    _D_vv,
    collision_frequencies,
    collision_term,
    precompute_collisions,
)


def flux_rows(x, r, gamma, scale, radial, closed):
    """Weighted angular and speed derivatives of h=f/F, one block per corner."""
    dx, dr = x[1] - x[0], r[1] - r[0]
    nx, nr = len(x), len(r)
    i, j = np.meshgrid(
        np.arange(0 if closed else -1, nx - int(closed)), np.arange(nr - int(closed)), indexing="ij"
    )
    i, j = i.ravel(), j.ravel()
    xc, rc = x[0] + (i + 0.5) * dx, r[0] + (j + 0.5) * dr
    speed = np.hypot(xc, rc)
    measure = 2 * np.pi * rc * dx * dr * np.exp(-(speed**2)) / np.pi**1.5 / 4
    directions = [(rc, -xc, _D_thth(speed, gamma, scale))]
    if radial:
        directions.append((xc, rc, _D_vv(speed, gamma, scale)))
    blocks = []
    row = np.arange(len(i))
    for a, b, diffusion in directions:
        weight = np.sqrt(measure * np.asarray(diffusion)) / speed
        for u, t in ((0, 0), (1, 0), (0, 1), (1, 1)):
            ax, ar = (1 - 2 * u) * a / dx, (1 - 2 * t) * b / dr
            rows, cols, values = [], [], []
            for p, q, coef in (
                (i + u, j + t, -ax - ar),
                (i + 1 - u, j + t, ax),
                (i + u, j + 1 - t, ar),
            ):
                inside = (p >= 0) & (p < nx) & (q < nr)
                rows.append(row[inside])
                cols.append((p * nr + q)[inside])
                values.append((weight * coef)[inside])
            blocks.append(
                sparse.coo_matrix(
                    (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                    shape=(len(i), nx * nr),
                ).tocsr()
            )
    return sparse.vstack(blocks, format="csr")


def audit(case, nv, nm, vmax, eps, all_bg, closed):
    c1 = case.startswith("C1")
    geom = compute_geometry(
        q=1.4 if c1 else 1.0,
        shat=0.1592 if c1 else 0.01,
        eps=eps,
        ns=(64 if nv == 96 else 96) if c1 else 8,
        nkx=3 if c1 else 1,
        nky=1,
        nvpar=nv,
        nmu=nm,
        vpar_max=vmax,
        kxmax=0.01 if c1 else 0.0,
        krhomax=0.0,
        Rref=1.0,
    )
    geom["bn"] = geom["bn"][:1]
    nu = 0.001 if c1 else (0.01 if case == "S1" else 0.05)
    radial = case not in ("S2pitch", "C1")
    mom = c1 or case == "S2cons"
    electron_mass = 2.7244e-4
    scales = [1.0, np.sqrt(electron_mass)] if all_bg else [1.0]
    backgrounds = (
        {
            "coll_bg_mas": np.array([1.0, electron_mass]),
            "coll_bg_signz": np.array([1.0, -1.0]),
            "coll_bg_tmp": np.ones(2),
            "coll_bg_de": np.ones(2),
            "coll_bg_vthrat": 1 / np.array(scales),
        }
        if all_bg
        else {}
    )
    p = GKParams(
        adiabatic_electrons=True,
        collisions=True,
        coll_freq_override=True,
        coll_freq=nu,
        coll_mass_conserve=closed,
        coll_pitch_angle=True,
        coll_en_scatter=radial,
        coll_friction=radial,
        coll_mom_conservation=mom,
        coll_ene_conservation=mom and radial,
        **backgrounds,
    )
    B = float(geom["bn"][0])
    x = np.asarray(geom["vpgr"])
    r = np.sqrt(2 * B * np.asarray(geom["mugr"]))
    X, R = (a.ravel() for a in np.meshgrid(x, r, indexing="ij"))
    E = X**2 + R**2
    F = np.exp(-E) / np.pi**1.5
    w = (np.outer(geom["intvp"], geom["intmu"]) * B).ravel()
    root = np.sqrt(w * F)
    # Work in Euclidean coordinates y=sqrt(w*F)*h. Each column is a state.
    pre = precompute_collisions(geom, p)

    def native(y, params=p, weights=pre):
        f = (y * (F / root)[:, None]).reshape(nv, nm, 1, 1, -1)
        rhs = np.asarray(collision_term(f, params, weights)).reshape(len(X), -1)
        return rhs * (root / F)[:, None]

    gammas = np.asarray(collision_frequencies(p)[1])[0]
    rows = [flux_rows(x, r, g, scale, radial, closed) for g, scale in zip(gammas, scales)]
    constraints = [X] if mom else []
    if mom and radial:
        constraints.append(E)
    if constraints:
        M = np.column_stack(constraints)
        U, _ = np.linalg.qr(rows[0] @ M)

    def candidate(y):
        h = y / root[:, None]
        out = np.zeros_like(y)
        for k, A in enumerate(rows):
            z = A @ h
            if k == 0 and constraints:
                z -= U @ (U.T @ z)
            out -= A.T @ z
        return out / root[:, None]

    # Relative left-null error ||m^T W C|| on all inputs, using self-adjointness.
    nulls = ([np.ones_like(X)] if closed else []) + ([] if all_bg else constraints)
    null_error = max(
        (
            np.linalg.norm(candidate((root * m)[:, None])) / (nu * np.linalg.norm(root * m))
            for m in nulls
        ),
        default=None,
    )
    if null_error is not None:
        assert null_error < 1e-8
    # Closed, density-conserving bare operator must annihilate F to be dissipative.
    bare_params = replace(p, coll_mom_conservation=False, coll_ene_conservation=False)
    native_equilibrium = native(root[:, None], bare_params)[:, 0]
    interior = np.zeros((nv, nm), dtype=bool)
    interior[2:-2, 2:-2] = True
    mask = interior.ravel()
    equilibrium_error = np.linalg.norm(native_equilibrium[mask]) / (nu * np.linalg.norm(root[mask]))
    isotropic_rate = None
    pitch_ratio = None
    if not radial and closed and not mom:
        y_iso = (root * E**2)[:, None]
        isotropic_rate = (y_iso[:, 0] @ candidate(y_iso)[:, 0]) / (nu * np.sum(y_iso**2))
        harmonic = X**2 - 0.5 * R**2
        y = (root * harmonic)[:, None]
        # l=2 Lorentz eigenvalue at each speed; weak integral on the truncated grid.
        exact = np.sum(-6 * w * F * harmonic**2 * np.asarray(_D_thth(np.sqrt(E), nu)) / E)
        pitch_ratio = (y[:, 0] @ candidate(y)[:, 0]) / exact
    drift_ratio = None
    if case == "S1":
        beam = np.exp(-((X - 3) ** 2 + R**2) / 0.2**2)
        speed = np.sqrt(E)
        psi = erf(speed) - 2 / np.sqrt(np.pi) * speed * np.exp(-E)
        expected = np.sum(w * beam * (-2 * nu * psi * X / speed**3))
        drift_ratio = (X * root) @ candidate((root * beam / F)[:, None])[:, 0] / expected
        assert abs(drift_ratio - 1) < 0.02
    for parity in [1] if c1 else [0, 1]:
        Q, _ = np.linalg.qr(
            np.column_stack(
                [
                    root * X ** (2 * i + parity) * R ** (2 * j)
                    for i in range(4)
                    for j in range(4 - i)
                ]
            )
        )
        old = Q.T @ native(Q) / nu
        new = Q.T @ candidate(Q) / nu
        vals, vecs = np.linalg.eigh((old + old.T) / 2)
        witness = vecs[:, -1]
        top = np.linalg.eigvalsh((new + new.T) / 2)[-1]
        assert top < 1e-9 and np.max(np.abs(new - new.T)) < 1e-9
        one_sided = None
        if constraints and not all_bg:
            # Apply the production output restoration to the dissipative bare candidate.
            bare_rhs = -(rows[0].T @ (rows[0] @ (Q / root[:, None]))) / root[:, None]
            for factor, moment in (("coll_mom_factor", X), ("coll_ene_factor", E)):
                amplitude = (root * moment) @ bare_rhs
                vector = np.asarray(pre[factor]).ravel() * (root / F)
                bare_rhs -= vector[:, None] * amplitude
            reduced = Q.T @ bare_rhs / nu
            one_sided = np.linalg.eigvalsh((reduced + reduced.T) / 2)[-1]
        yield [
            case,
            nv,
            nm,
            eps,
            "ii+ie" if all_bg else "ii",
            closed,
            parity,
            vals[-1],
            witness @ new @ witness,
            top,
            null_error,
            drift_ratio,
            equilibrium_error,
            one_sided,
            pitch_ratio,
            isotropic_rate,
        ]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "nv",
            "nmu",
            "eps",
            "background",
            "closed",
            "parity",
            "native_max",
            "corrected_witness",
            "corrected_max",
            "null_residual",
            "beam_drag_ratio",
            "native_bare_interior_F_residual",
            "candidate_output_only_max",
            "pitch_l2_ratio",
            "pitch_radial_quartic_rate",
        ]
    )
    cases = [(name, 64, 32, 4.0, 1e-6, False) for name in ("S2pitch", "S2test", "S2cons")]
    cases += [("S2pitch", 128, 64, 4.0, 1e-6, False)]
    cases += [("S1", n, n // 4, 4.5, 1e-6, False) for n in (288, 384)]
    cases += [
        (name, n, n // 6, 3.0, eps, bg)
        for name in ("C1", "C1full")
        for n, eps in ((96, 0.1), (96, 0.2), (144, 0.1))
        for bg in (False, True)
    ]
    for args in cases:
        for closed in (False, True):
            writer.writerows(audit(*args, closed))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
