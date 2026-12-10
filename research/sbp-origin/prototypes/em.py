"""Item 5: electromagnetic constrained origin.

At k_perp = 0 Ampere's law forces zero parallel current in every cell, and the inductive
field is unrestricted, so the multiplier is a local parallel field e = R / sigma that
keeps A x = 0; charge then stays zero because Q dx/dt = -S A x. B_par obeys local
perpendicular pressure balance, B_par = -kappa sum_cell zeta M x with
kappa = beta / (1 + beta sum_cell zeta^2 M) and h = x + zeta B_par, zeta_b = 2 mu_b.
Energy E = x^T M H x / 2 with M H symmetric and positive definite (kappa s < 1).
Dissipation enters as -H^-T P^T D P with P removing the cell modes H^-1 u_i in the
M H metric, so charge is untouched and dE/dt = -x^T P^T D P x.
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python em.py
"""

import os
import json
import sys

import numpy as np
from scipy.linalg import null_space, orth

from dissipation import Dissipative


class EMOrigin(Dissipative):
    def __init__(self, scheme, ns, nv, beta=0.5, bpar=True, **kw):
        self.beta, self.bpar = beta, bpar
        super().__init__(scheme, ns, nv, **kw)

    def field_map(self):
        ns, nv, n = self.ns, self.nv, len(self.Mw)
        size = ns * nv
        zeta = np.zeros(n)
        cell = np.zeros(n, int)
        for b, (sp, cb, c) in enumerate(self.blocks):
            mu = c.mu
            zeta[b * size:(b + 1) * size] = 2 * mu * c.active.reshape(-1)
            cell[b * size:(b + 1) * size] = np.repeat(np.arange(ns), nv)
        H = np.eye(n)
        if self.bpar:
            for i in range(ns):
                idx = np.flatnonzero((cell == i) & self.act)
                v = self.Mw[idx] * zeta[idx]
                kappa = self.beta / (1 + self.beta * (zeta[idx] @ v))
                H[np.ix_(idx, idx)] -= kappa * np.outer(zeta[idx], v)
        self.H, self.zeta, self.cell = H, zeta, cell
        return H

    def build(self, gauge=None):
        if not hasattr(self, "Dterms"):
            self.terms()
        H = self.field_map()
        n = len(self.Mw)
        act = self.act
        Hinv = np.zeros((n, n))
        Hinv[np.ix_(act, act)] = np.linalg.inv(H[np.ix_(act, act)])
        Y = self.Mw[:, None] * H                           # energy metric M H
        Ut = Hinv @ self.U                                  # cell modes H^-1 u_i
        P = np.eye(n) - Ut @ np.linalg.solve(Ut.T @ Y @ Ut, Ut.T @ Y)
        # project the raw terms again so the projection matches the M H metric
        Draw =self.D0 + self.Dterms["velocity"] + self.Dterms["collisions"]
        self.Dp = P.T @ Draw @ P
        self.P_em, self.Y, self.Hinv = P, Y, Hinv
        rhs = self.Kx @ H - Hinv.T @ self.Dp
        R = self.A @ (self.Minv[:, None] * rhs)
        e = R / self.sigma[:, None]
        self.D = self.Dp
        self.L = self.Minv[:, None] * (rhs + self.Fa @ e)
        return self.L

    def constraint(self):
        return np.vstack([self.Q, self.A])

    def basis(self):
        act = np.flatnonzero(self.act)
        Z = null_space(self.constraint()[:, act], rcond=1e-12)
        Ya = self.Y[np.ix_(act, act)]
        w, V = np.linalg.eigh((Ya + Ya.T) / 2)
        root = V @ np.diag(np.sqrt(w)) @ V.T
        Yb = orth(root @ Z)
        B = np.zeros((len(self.Mw), Yb.shape[1]))
        B[act] = np.linalg.solve(root, Yb)
        return B

    def checks(self):
        L, G, Y = self.L, self.constraint(), self.Y
        act = self.act
        B = self.basis()
        scale = np.abs(L[np.ix_(act, act)]).max()
        Ya = Y[np.ix_(act, act)]
        HE = B.T @ (Y @ (L @ B))
        DB = B.T @ self.Dp @ B
        charge_D = np.abs(self.U.T @ self.Hinv.T @ self.Dp).max() / np.abs(self.Dp).max()
        return dict(
            dim=B.shape[1],
            metric_symmetric=np.abs(Ya - Ya.T).max() / np.abs(Ya).max(),
            metric_min_eig=np.linalg.eigvalsh((Ya + Ya.T) / 2).min() / np.linalg.eigvalsh((Ya + Ya.T) / 2).max(),
            invariance=np.abs(G @ L @ B).max() / (np.abs(G).max() * scale),
            energy_rate_equals_minus_xDx=np.abs((HE + HE.T) / 2 + DB).max() / np.abs(HE).max(),
            max_sym_eig=np.linalg.eigvalsh((HE + HE.T) / 2).max() / np.abs(HE).max(),
            dissipation_charge=charge_D,
            dissipation_equals_raw_on_constraint=np.abs(DB - B.T @ (self.D0 + self.Dterms["velocity"] + self.Dterms["collisions"]) @ B).max() / np.abs(DB).max(),
        ), B

    def stepping(self, steps=400, safety=0.9):
        B = self.basis()
        Pr = B @ (B.T @ self.Y)                          # projector, orthogonal in M H
        HE = B.T @ (self.Y @ (self.L @ B))
        dt = safety * 2 * np.sqrt(2) / np.abs(np.linalg.eigvals(HE)).max()
        x = Pr @ (np.random.default_rng(0).standard_normal(len(self.Mw)) * self.act)
        G = self.constraint()
        energy = [x @ self.Y @ x]
        drift = up = 0.0
        for _ in range(steps):
            L = self.L
            k1 = L @ x; k2 = L @ (x + dt / 2 * k1); k3 = L @ (x + dt / 2 * k2); k4 = L @ (x + dt * k3)
            x = Pr @ (x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            e = x @ self.Y @ x
            up = max(up, (e - energy[-1]) / energy[0]); energy.append(e)
            drift = max(drift, np.abs(G @ x).max() / (np.abs(G).max() * np.abs(x).max()))
        return dict(dt=dt, constraint_drift=drift, energy_increase=up, energy_ratio=energy[-1] / energy[0])


if __name__ == "__main__":
    out = []
    for scheme in ("sbp_4_1", "sbp_4_2"):
        for ns in (16, 17):
            for bpar in (False, True):
                o = EMOrigin(scheme, ns, 16, bpar=bpar)
                r, B = o.checks()
                r = dict(scheme=scheme, ns=ns, bpar=bpar, **r, **o.stepping())
                out.append(r)
                print(json.dumps({k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in r.items()}))
                sys.stdout.flush()
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "em.json"), "w"), indent=1, default=float)
