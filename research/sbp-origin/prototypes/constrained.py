"""Constrained kinetic electrostatic origin: rho = 0 enforced by an E_parallel multiplier.

Blocks b = (species, mu) each use the merged energy-box mixed-flux orbit from check.py.
With x the stacked hhat = f/(n F_M) and block weight c_b = n_s w_mu:
    M_b dx_b/dt = c_b T_s vth_s K_b (x_b + (Z_s/T_s) phi),   M_b = c_b T_s m_b.
Charge content per cell Q x = sum_b c_b Z_s 1_v^T m_b x_b and current A x =
sum_b c_b Z_s vth_s a_b^T x_b. The orbit gives Q dx/dt = -S A x, so rho = 0 needs SAx = 0
and phi solves (S^T sigma S) phi = S^T R x with sigma the cell conductivity.
Run: PYTHONPATH=<repo> JAX_PLATFORMS=cpu python constrained.py
"""

import os
import json
import sys

import numpy as np
from scipy.linalg import null_space, orth

from check import Case

SPECIES = [dict(Z=1.0, n=1.0, T=1.0, vth=1.0), dict(Z=-1.0, n=1.0, T=1.0, vth=5.0)]
MUS = [(0.3, 0.6), (1.2, 0.3), (3.0, 0.1)]


class Origin:
    def __init__(self, scheme, ns, nv, eps=0.18):
        self.blocks = []
        for sp in SPECIES:
            for mu, wmu in MUS:
                c = Case(scheme, ns, nv, "energy", mu=mu, eps=eps, merge=True)
                self.blocks.append((sp, sp["n"] * wmu, c))
        c0 = self.blocks[0][2]
        self.S, self.ns, self.nv = c0.S, ns, nv
        nb, size = len(self.blocks), ns * nv
        n = nb * size
        self.Kx = np.zeros((n, n))   # c T vth K, acting on x
        self.Mw = np.zeros(n)        # energy weight
        self.Q = np.zeros((ns, n))
        self.A = np.zeros((ns, n))
        self.Fa = np.zeros((n, ns))  # force column per unit (S phi): -c Z vth a
        for b, (sp, cb, c) in enumerate(self.blocks):
            sl = slice(b * size, (b + 1) * size)
            self.Kx[sl, sl] = cb * sp["T"] * sp["vth"] * c.K
            self.Mw[sl] = cb * sp["T"] * c.m.reshape(-1)
            for i in range(ns):
                cells = slice(b * size + i * nv, b * size + (i + 1) * nv)
                self.Q[i, cells] = cb * sp["Z"] * c.m[i]
                self.A[i, cells] = cb * sp["Z"] * sp["vth"] * c.a[i]
                self.Fa[cells, i] = -cb * sp["Z"] * sp["vth"] * c.a[i]
        self.act = self.Mw > 0
        self.Minv = np.where(self.act, 1 / np.where(self.act, self.Mw, 1), 0)
        # current rate per unit (S phi) is -sigma; sigma > 0
        self.sigma = -np.diag(self.A @ (self.Minv[:, None] * self.Fa))
        self.build()

    def build(self, gauge=None):
        """Constrained generator L_c; gauge adds a fixed ker(S) vector map to phi (must not matter)."""
        S, sig = self.S, self.sigma
        R = self.A @ (self.Minv[:, None] * self.Kx)          # unconstrained current rate
        E = S.T @ (sig[:, None] * S)
        self.phi_map = np.linalg.pinv(E, rcond=1e-12) @ (S.T @ R)
        if gauge is not None:
            self.phi_map = self.phi_map + gauge
        self.L = self.Minv[:, None] * (self.Kx + self.Fa @ (S @ self.phi_map))
        return self.L

    def constraint(self):
        return np.vstack([self.Q, self.S @ self.A])

    def basis(self):
        """M-orthonormal basis of the active constraint set {Qx = 0, SAx = 0}."""
        act = np.flatnonzero(self.act)
        G = self.constraint()[:, act]
        Z = null_space(G, rcond=1e-12)
        r = np.sqrt(self.Mw[act])
        Y = orth(r[:, None] * Z)                       # orthonormal in the scaled metric
        B = np.zeros((len(self.Mw), Y.shape[1]))
        B[act] = Y / r[:, None]
        return B

    def checks(self):
        S, L, n = self.S, self.L, len(self.Mw)
        B = self.basis()
        scale = np.abs(L[np.ix_(self.act, self.act)]).max()
        G = self.constraint()
        invariance = np.abs(G @ L @ B).max() / (np.abs(G).max() * scale)
        H = B.T @ (self.Mw[:, None] * (L @ B))        # generator in M-orthonormal coordinates
        skew = np.abs(H + H.T).max() / np.abs(H).max()
        # gauge: any ker(S) addition to phi leaves L unchanged
        ker = null_space(S, rcond=1e-12)
        rng = np.random.default_rng(1)
        L0 = L.copy()
        L1 = self.build(gauge=ker @ rng.standard_normal((ker.shape[1], n)))
        gauge = np.abs(L1 - L0).max() / scale
        self.build()
        return dict(dim=B.shape[1], ker_S=ker.shape[1], invariance=invariance, skew=skew,
                    gauge=gauge), B, H, ker

    def checkerboard(self, B, H, ker):
        """Modes carrying a checkerboard current, and whether that current is conserved."""
        if ker.shape[1] < 2:
            return dict(checkerboard=None)
        ones = np.ones(self.ns) / np.sqrt(self.ns)
        cb = ker - np.outer(ones, ones @ ker)
        cb = orth(cb)[:, 0]
        Ax = self.A @ B                                  # current of each basis vector
        beta_rate = cb @ (self.A @ self.L @ B)           # d/dt of the checkerboard current
        beta = cb @ Ax
        w, V = np.linalg.eig(H)
        freq = np.abs(w.imag)
        carried = np.abs(cb @ (Ax @ V)) / np.maximum(np.linalg.norm(Ax @ V, axis=0), 1e-300)
        hit = carried > 1e-6
        return dict(
            checkerboard_rate=float(np.abs(beta_rate).max() / np.abs(self.A @ self.L @ B).max()),
            checkerboard_static=float(np.abs(beta).max() / np.abs(Ax).max()),
            modes_with_checkerboard=int(hit.sum()),
            their_freq=[float(f) for f in np.unique(np.round(freq[hit], 6))[:6]],
            max_freq=float(freq.max()),
            zero_modes=int((freq < 1e-9 * freq.max()).sum()),
        )

    def stepping(self, steps=400, safety=0.9):
        """RK4 plus M-orthogonal projection onto the constraint set; energy must not increase."""
        B = self.basis()
        P = B @ (B.T * self.Mw)                            # M-orthogonal projector
        H = B.T @ (self.Mw[:, None] * (self.L @ B))
        dt = safety * 2 * np.sqrt(2) / np.abs(np.linalg.eigvals(H)).max()
        x = P @ np.random.default_rng(0).standard_normal(len(self.Mw))
        energy = [x @ (self.Mw * x)]
        worst_c, worst_up = 0.0, 0.0
        G = self.constraint()
        for _ in range(steps):
            k1 = self.L @ x
            k2 = self.L @ (x + dt / 2 * k1)
            k3 = self.L @ (x + dt / 2 * k2)
            k4 = self.L @ (x + dt * k3)
            x = P @ (x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            e = x @ (self.Mw * x)
            worst_up = max(worst_up, (e - energy[-1]) / energy[0])
            energy.append(e)
            worst_c = max(worst_c, np.abs(G @ x).max() / (np.abs(G).max() * np.abs(x).max()))
        return dict(dt=dt, steps=steps, constraint_drift=worst_c, energy_increase=worst_up,
                    energy_ratio=energy[-1] / energy[0])


if __name__ == "__main__":
    out = []
    for scheme in ("sbp_4_1", "sbp_4_2"):
        for ns in (16, 17):
            o = Origin(scheme, ns, 16)
            r, B, H, ker = o.checks()
            r = dict(scheme=scheme, ns=ns, **r, **o.checkerboard(B, H, ker), **o.stepping())
            out.append(r)
            print(json.dumps({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()}))
            sys.stdout.flush()
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "constrained.json"), "w"), indent=1)
