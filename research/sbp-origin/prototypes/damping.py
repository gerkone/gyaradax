"""How much energy option 2 (removing the checkerboard current) takes, three ways.

base:       constraints rho = 0, S Gamma = 0; checkerboard current free.
projection: base dynamics, then M-orthogonal projection onto beta = 0 after every RK4 step.
multiplier: a second multiplier lambda along the checkerboard field inside every stage,
            so the field e = S phi + lambda c keeps dGamma/dt uniform; projection only
            cleans roundoff.
"""
import numpy as np
from scipy.linalg import null_space, orth
from constrained import Origin


def basis(o, G):
    act = np.flatnonzero(o.act); r = np.sqrt(o.Mw[act])
    Y = orth(r[:, None] * null_space(G[:, act], rcond=1e-12))
    B = np.zeros((len(o.Mw), Y.shape[1])); B[act] = Y / r[:, None]
    return B


def run(o, L, P, x, dt, T):
    e0 = x @ (o.Mw * x)
    for _ in range(int(round(T / dt))):
        k1 = L @ x; k2 = L @ (x + dt/2*k1); k3 = L @ (x + dt/2*k2); k4 = L @ (x + dt*k3)
        x = P @ (x + dt/6*(k1 + 2*k2 + 2*k3 + k4))
    return (x @ (o.Mw * x)) / e0



if __name__ == "__main__":
    for scheme in ("sbp_4_1", "sbp_4_2"):
        o = Origin(scheme, 16, 16)
        ker = null_space(o.S, rcond=1e-12); one = np.ones(o.ns) / 4
        cb = orth(ker - np.outer(one, one @ ker))[:, 0]
        # multiplier generator: e = sigma^-1 (R - kappa 1), kappa so that 1.e = 0
        R = o.A @ (o.Minv[:, None] * o.Kx)
        si = 1 / o.sigma
        kappa = (si @ R) / si.sum()
        e = si[:, None] * (R - kappa[None, :])
        L3 = o.Minv[:, None] * (o.Kx + o.Fa @ e)
        G2 = o.constraint(); G3 = np.vstack([G2, cb @ o.A])
        B2, B3 = basis(o, G2), basis(o, G3)
        P2, P3 = B2 @ (B2.T * o.Mw), B3 @ (B3.T * o.Mw)
        H3 = B3.T @ (o.Mw[:, None] * (L3 @ B3))
        inv3 = np.abs(G3 @ L3 @ B3).max() / (np.abs(G3).max() * np.abs(L3[np.ix_(o.act, o.act)]).max())
        print(f"{scheme}: multiplier invariance {inv3:.1e}, skew {np.abs(H3 + H3.T).max() / np.abs(H3).max():.1e}")
        H2 = B2.T @ (o.Mw[:, None] * (o.L @ B2))
        fmax = np.abs(np.linalg.eigvals(H2)).max()
        x0 = B3 @ (B3.T @ (o.Mw * (np.random.default_rng(0).standard_normal(len(o.Mw)) * o.act)))
        T = 10.0
        for frac in (0.9, 0.45, 0.225):
            dt = frac * 2 * np.sqrt(2) / fmax
            rb = run(o, o.L, P2, x0, dt, T)
            rp = run(o, o.L, P3, x0, dt, T)
            rm = run(o, L3, P3, x0, dt, T)
            print(f"  dt={dt:.2e} ({frac} of RK4 limit), T={T}: energy lost  base {1-rb:.2e}  "
                  f"projection {1-rp:.2e}  multiplier {1-rm:.2e}   extra from projection {rb-rp:.2e}")
