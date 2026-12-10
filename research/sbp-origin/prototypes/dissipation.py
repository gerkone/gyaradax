"""Item 4: charge-exact, energy-dissipative damping and collisions on the constrained origin.

All terms enter as M dx/dt = ... - D x with D symmetric positive semidefinite, so the
energy rate is -x^T D x. The charge rate of a term is sum over a cell of (Z/T)(-D x),
so D must annihilate u_i = Z_s/T_s on every node of cell i.

- parallel curvature damping: the existing form D0 = Phi^T delta^T G delta Phi (delta the
  periodic second difference along s on f = F_M x), wrapped as P^T D0 P with
  P = I - U (U^T M U)^-1 U^T M. P is cell-local, P u_i = 0, and P x = x whenever the
  cell charge Q x is zero, so on the constraint set the dissipation equals D0 exactly.
- v_par fourth-difference dissipation: L^T K L on x per cell, L the second difference over
  interior active nodes only, so L 1 = 0 and each species keeps its cell density.
- collisions (model: drag-diffusion in v_par, closed at the energy face):
  Delta^T nu Delta on x, Delta the first difference between adjacent active nodes.
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python dissipation.py
"""

import os
import json
import sys

import numpy as np

from constrained import Origin


def active_range(act):
    idx = np.flatnonzero(act)
    return idx.min(), idx.max()


class Dissipative(Origin):
    def __init__(self, scheme, ns, nv, disp_par=1.0, disp_vp=0.5, nu=0.3, **kw):
        self.coef = dict(disp_par=disp_par, disp_vp=disp_vp, nu=nu)
        super().__init__(scheme, ns, nv, **kw)

    def terms(self):
        ns, nv, n = self.ns, self.nv, len(self.Mw)
        size = ns * nv
        D0 = np.zeros((n, n)); Dv = np.zeros((n, n)); Dc = np.zeros((n, n))
        U = np.zeros((n, ns))
        for b, (sp, cb, c) in enumerate(self.blocks):
            off = b * size
            node = lambda i, k: off + i * nv + k
            w = c.dv * c.theta
            # parallel: rows of delta at (i, k), acting on f = F_M x
            for i in range(ns):
                for k in range(nv):
                    if not c.active[i, k]:
                        continue
                    U[node(i, k), i] = sp["Z"] / sp["T"]
                    g = self.coef["disp_par"] / 12 * cb * sp["T"] * w[i, k] * sp["vth"] * abs(c.v[k]) / c.FM[i, k]
                    row = np.zeros(n)
                    for j, wt in (((i - 1) % ns, 1.0), (i, -2.0), ((i + 1) % ns, 1.0)):
                        if c.active[j, k]:
                            row[node(j, k)] += wt * c.FM[j, k]
                    D0 += g * np.outer(row, row)
            for i in range(ns):
                lo, hi = active_range(c.active[i])
                scale = cb * sp["T"] * c.N[i] * c.J[i] * c.dv
                # v_par fourth difference: interior second differences only
                for k in range(lo + 1, hi):
                    row = np.zeros(n)
                    row[[node(i, k - 1), node(i, k), node(i, k + 1)]] = (1.0, -2.0, 1.0)
                    kv = self.coef["disp_vp"] / 12 * scale * c.FM[i, k] * sp["vth"]
                    Dv += kv * np.outer(row, row)
                # collisions: closed drag-diffusion faces between adjacent active nodes
                for k in range(lo, hi):
                    row = np.zeros(n)
                    row[[node(i, k), node(i, k + 1)]] = (-1.0, 1.0)
                    face = 0.5 * (c.FM[i, k] + c.FM[i, k + 1])
                    Dc += self.coef["nu"] * scale * face / (2 * c.dv**2) * np.outer(row, row)
        Mw = self.Mw
        P = np.eye(n) - U @ np.linalg.solve(U.T @ (Mw[:, None] * U), (U.T * Mw))
        self.U, self.P, self.D0 = U, P, D0
        self.Dterms = {"parallel": P.T @ D0 @ P, "velocity": Dv, "collisions": Dc}
        return self.Dterms

    def build(self, gauge=None):
        S, sig = self.S, self.sigma
        D = sum(self.terms().values()) if not hasattr(self, "Dterms") else sum(self.Dterms.values())
        self.D = D
        rhs = self.Kx - D
        R = self.A @ (self.Minv[:, None] * rhs)
        E = S.T @ (sig[:, None] * S)
        self.phi_map = np.linalg.pinv(E, rcond=1e-12) @ (S.T @ R)
        if gauge is not None:
            self.phi_map = self.phi_map + gauge
        self.L = self.Minv[:, None] * (rhs + self.Fa @ (S @ self.phi_map))
        return self.L

    def term_checks(self, B):
        out = {}
        for name, D in self.Dterms.items():
            scale = np.abs(D).max()
            charge = np.abs(self.U.T @ D).max() / (scale * np.abs(self.U).max())
            sym = np.abs(D - D.T).max() / scale
            mineig = np.linalg.eigvalsh((D + D.T) / 2).min() / np.linalg.eigvalsh((D + D.T) / 2).max()
            out[name] = dict(charge=charge, symmetric=sym, min_eig=mineig)
        same = B.T @ (self.Dterms["parallel"] - self.D0) @ B
        out["parallel_equals_D0_on_constraint"] = np.abs(same).max() / np.abs(B.T @ self.D0 @ B).max()
        return out

    def system_checks(self, B):
        L, G = self.L, self.constraint()
        scale = np.abs(L[np.ix_(self.act, self.act)]).max()
        invariance = np.abs(G @ L @ B).max() / (np.abs(G).max() * scale)
        H = B.T @ (self.Mw[:, None] * (L @ B))
        DB = B.T @ self.D @ B
        energy_identity = np.abs((H + H.T) / 2 + DB).max() / np.abs(DB).max()
        sym_max = np.linalg.eigvalsh((H + H.T) / 2).max() / np.abs(np.linalg.eigvalsh((H + H.T) / 2)).max()
        return dict(invariance=invariance, energy_rate_equals_minus_xDx=energy_identity,
                    max_sym_eig=sym_max)


if __name__ == "__main__":
    out = []
    for scheme in ("sbp_4_1", "sbp_4_2"):
        o = Dissipative(scheme, 17, 16)
        B = o.basis()
        r = dict(scheme=scheme, ns=17, terms=o.term_checks(B), system=o.system_checks(B),
                 stepping=o.stepping())
        out.append(r)
        print(json.dumps(r, default=lambda v: f"{v:.2e}"))
        sys.stdout.flush()
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dissipation.json"), "w"),
              indent=1, default=float)
