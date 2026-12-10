"""Production-grid check of the constrained origin: real circular geometry and velocity grid.

Kinetic benchmark config (configs/kinetic/nonlinear/benchmark.yaml): q 3.16, shat 3.82,
eps 0.19, nvpar 32, nmu 12, mass ratio 0.000272, T_e/T_i 1.72. Production SBP matrix,
bn, ffun, vpgr, mugr, intvp, intmu, fmaxwl. Fourth-order velocity stencil, merged energy box.
Exact checks use sparse matrices and random constrained vectors.
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python prod.py
"""

import os
import json
import sys
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators.precompute import linear_precompute
from gyaradax.operators.sbp_parallel import sbp_parallel_rhs
from check import periodic_sbp

MAS, TMP, Z = np.array([1.0, 0.000272]), np.array([1.0, 1.72]), np.array([1.0, -1.0])


def c4(a):
    """Fourth-order skew C with row sums a over a contiguous active range, closed faces."""
    H = np.cumsum(a)
    H[-1] = 0.0
    return c4_from_H(H)


def c4_from_H(H):
    """Fourth-order skew C from face primitives H_k (right face of node k)."""
    n = len(H)
    b = np.zeros(n)
    b[: n - 2] = -(H[: n - 2] + H[1 : n - 1]) / 12
    C = np.zeros((n, n))
    for k in range(n - 1):
        C[k, k + 1] = H[k] - b[k] - (b[k - 1] if k >= 1 else 0.0)
    for k in range(n - 2):
        C[k, k + 2] = b[k]
    return C - C.T


def setup(scheme, ns, eps, nvpar=32, nmu=12, vmax=3.0, temperatures=TMP):
    geom = compute_geometry(q=3.1621, shat=3.816, eps=eps, ns=ns, nkx=1, nky=2, nvpar=nvpar, nmu=nmu, vpar_max=vmax)
    params = GKParams(parallel_closure=scheme, adiabatic_electrons=False, nlapar=False, nlbpar=False,
                      drive_scale=0, disp_vp=0, disp_x=0, disp_y=0, disp_par=0, mixed_precision=False,
                      non_linear=False, dt=1e-4)
    params = replace(params, mas=jnp.asarray(MAS), signz=jnp.asarray(Z), vthrat=jnp.asarray(np.sqrt(temperatures / MAS)),
                     de=jnp.ones(2), tmp=jnp.asarray(temperatures), rlt=jnp.zeros(2), rln=jnp.zeros(2))
    return geom, params


class Prod:
    def __init__(self, scheme, ns, eps=0.19, model="es", merge="always", *, nvpar=32, nmu=12, vmax=3.0, temperatures=TMP):
        self.model, self.merge = model, merge
        geom, params = setup(scheme, ns, eps, nvpar, nmu, vmax, temperatures)
        self.geom, self.params = geom, params
        thermal_speed = np.sqrt(temperatures / MAS)
        S, N, _ = periodic_sbp(scheme, ns)
        self.S, self.N, self.ns = S, N, ns
        B = np.asarray(geom["bn"]).reshape(-1)
        J = 1 / np.abs(np.asarray(geom["ffun"]).reshape(-1))
        v = np.asarray(geom["vpgr"]).reshape(-1)
        mu = np.asarray(geom["mugr"]).reshape(-1)
        dv = float(np.asarray(geom["intvp"]).reshape(-1)[0])
        wmu = np.asarray(geom["intmu"]).reshape(-1)
        self.v, self.nv, self.B = v, len(v), B
        nv = self.nv
        blocks, Ks, Mw, Qr, Ar = [], [], [], [], []
        for s_ in range(2):
            for j, m in enumerate(mu):
                FM = np.exp(-v[None] ** 2 - 2 * m * B[:, None])
                a_inf = dv * v[None] * FM
                theta = self.energy_box(a_inf, m, dv, v, B, self.merge)
                a = theta * a_inf
                mm = N[:, None] * J[:, None] * dv * theta * FM
                act = theta > 0
                cb = wmu[j]
                Cs = []
                for i in range(ns):
                    idx = np.flatnonzero(act[i])
                    C = np.zeros((nv, nv))
                    C[np.ix_(idx, idx)] = c4(a[i, idx])
                    Cs.append(C)
                K = np.zeros((ns, nv, ns, nv))
                for i in range(ns):
                    for jj in range(ns):
                        if i == jj or S[i, jj] == 0:
                            continue
                        small, big = (i, jj) if act[i].sum() <= act[jj].sum() else (jj, i)
                        X = np.diag((a[small] + a[big]) / 2) + (Cs[small] - Cs[big]) / 2
                        idx = np.flatnonzero(act[small]); lo, hi = idx.min(), idx.max()
                        for k in np.flatnonzero(~act[small]):
                            X[lo if k < lo else hi] += X[k]; X[k] = 0
                        K[i, :, jj, :] = -S[i, jj] * (X if small == i else X.T)
                scale = cb * temperatures[s_] * thermal_speed[s_]
                Ks.append(sp.csr_matrix(scale * K.reshape(ns * nv, ns * nv)))
                Mw.append((cb * temperatures[s_] * mm).reshape(-1))
                Qr.append(cb * Z[s_] * mm)
                Ar.append(cb * Z[s_] * thermal_speed[s_] * a)
                blocks.append(dict(species=s_, mu=m, theta=theta, a_inf=a_inf, C=Cs, act=act, FM=FM, a=a))
        self.blocks = blocks
        self.Kx = sp.block_diag(Ks, format="csr")
        self.Mw = np.concatenate(Mw)
        self.act = self.Mw > 0
        self.Minv = np.where(self.act, 1 / np.where(self.act, self.Mw, 1), 0)
        nb, size = len(blocks), ns * nv
        rows, cols, qv, av = [], [], [], []
        for b in range(nb):
            for i in range(ns):
                for k in range(nv):
                    rows.append(i); cols.append(b * size + i * nv + k)
                    qv.append(Qr[b][i, k]); av.append(Ar[b][i, k])
        n = nb * size
        self.Q = sp.csr_matrix((qv, (rows, cols)), shape=(ns, n))
        self.A = sp.csr_matrix((av, (rows, cols)), shape=(ns, n))
        self.Fa = -self.A.T.tocsr()                       # force column per unit field
        self.sigma = -(self.A @ sp.diags(self.Minv) @ self.Fa).diagonal()
        self.G = sp.vstack([self.Q, self.A if model == "em" else sp.csr_matrix(S) @ self.A]).toarray()
        Ga = self.G[:, self.act] / np.sqrt(self.Mw[self.act])[None]
        self.Gpinv = np.linalg.pinv(Ga @ Ga.T, rcond=1e-13)
        Es = S.T @ (self.sigma[:, None] * S)
        self.Epinv = np.linalg.pinv(Es, rcond=1e-12)

    @staticmethod
    def energy_box(a_inf, mu, dv, v, B, merge):
        ns, nv = a_inf.shape
        V = -v[0] + dv / 2
        def tail(i, cut):
            k = np.arange(1, 400); vext = -V - (k - 0.5) * dv
            return np.sum(dv * vext * np.exp(-vext**2 - 2 * mu * B[i])) + np.sum(a_inf[i][v < cut])
        ref = tail(int(np.argmin(B)), -V)
        theta = np.zeros((ns, nv))
        for i in range(ns):
            for e in range(nv // 2):
                t = 1.0 - (ref - tail(i, v[e] - 1e-12)) / a_inf[i, e]
                if 0.0 <= t <= 1.0:
                    theta[i, e + 1 : nv - 1 - e] = 1.0
                    if merge == "fixed":
                        theta[i] = 1.0
                    elif merge == "always" or (merge == "half" and t < 0.5):
                        extra = t * a_inf[i, e] / a_inf[i, e + 1]
                        theta[i, e + 1] = theta[i, nv - 2 - e] = 1.0 + extra
                    else:
                        theta[i, e] = theta[i, nv - 1 - e] = t
                    break
            else:
                raise RuntimeError("no cut weight")
        return theta

    def field(self, x):
        R = self.A @ (self.Minv * (self.Kx @ x))
        if self.model == "em":
            return R / self.sigma
        return self.S @ (self.Epinv @ (self.S.T @ R))

    def L(self, x):
        return self.Minv * (self.Kx @ x + self.Fa @ self.field(x))

    def project(self, x):
        y = x * self.act
        lam = self.Gpinv @ (self.G @ y)
        return y - (self.G.T @ lam) * self.Minv

    def checks(self, trials=20):
        rng = np.random.default_rng(0)
        K = self.Kx
        act = self.act
        Ka = K[act][:, act]
        skewK = abs(Ka + Ka.T).max() / abs(Ka).max()
        cont = (self.Q @ sp.diags(self.Minv) @ K + sp.csr_matrix(self.S) @ self.A)
        cont = abs(cont).max() / abs(sp.csr_matrix(self.S) @ self.A).max()
        maxwell = np.abs(K @ act.astype(float)).max() / abs(Ka).max()
        inv, skew = 0.0, 0.0
        for _ in range(trials):
            x = self.project(rng.standard_normal(len(self.Mw)))
            y = self.project(rng.standard_normal(len(self.Mw)))
            Lx, Ly = self.L(x), self.L(y)
            inv = max(inv, np.abs(self.G @ Lx).max() / (np.abs(self.G).max() * np.abs(Lx).max()))
            num = y @ (self.Mw * Lx) + x @ (self.Mw * Ly)
            den = np.sqrt(y @ (self.Mw * y)) * np.sqrt(Lx @ (self.Mw * Lx))
            skew = max(skew, abs(num) / den)
        return dict(skew_K=skewK, continuity=cont, maxwell=maxwell, invariance=inv, constrained_skew=skew)

    def mirror_offset(self):
        worst = ref = 0.0
        for blk in self.blocks:
            for i in range(self.ns):
                for j in range(self.ns):
                    if i == j or self.S[i, j] == 0:
                        continue
                    full = (blk["theta"][i] == 1) & (blk["theta"][j] == 1)
                    inner = full.copy()
                    for sh in (1, 2):
                        inner &= np.roll(full, sh) & np.roll(full, -sh)
                    inner[[0, 1, -2, -1]] = False
                    rows = np.flatnonzero(inner)
                    if not len(rows):
                        continue
                    # unmodified primitive: includes the exact tail below the grid
                    Hi = c4_from_H(self.tail_below_grid(blk, i) + np.cumsum(blk["a_inf"][i]))
                    Hj = c4_from_H(self.tail_below_grid(blk, j) + np.cumsum(blk["a_inf"][j]))
                    d = (blk["C"][i] - blk["C"][j]) - (Hi - Hj)
                    worst = max(worst, np.abs(d[np.ix_(rows, rows)]).max())
                    ref = max(ref, np.abs((Hi - Hj)[np.ix_(rows, rows)]).max())
        return worst / ref if ref else 0.0

    def tail_below_grid(self, blk, i):
        dv = self.v[1] - self.v[0]; V = -self.v[0] + dv / 2
        k = np.arange(1, 400); vext = -V - (k - 0.5) * dv
        return np.sum(dv * vext * np.exp(-vext**2 - 2 * blk["mu"] * self.B[i]))

    def production_orbit(self, x):
        """Production SBP orbit (fields zero, no damping) on the same f = F_M x."""
        pre = linear_precompute(self.geom, self.params)
        ns, nv = self.ns, self.nv
        f = np.zeros((2, nv, 12, ns, 1, 2))
        assert abs(float(np.asarray(pre["ky_b"]).ravel()[0])) == 0 and int(np.asarray(self.geom["ixplus"])[0, 0]) == 0
        size = ns * nv
        for b, blk in enumerate(self.blocks):
            j = b % 12
            f[blk["species"], :, j, :, 0, 0] = (x[b * size:(b + 1) * size].reshape(ns, nv) * blk["FM"]).T
        zero = jnp.zeros((ns, 1, 2))
        out = np.asarray(sbp_parallel_rhs(jnp.asarray(f), zero, None, None, self.params, pre))
        y = np.zeros_like(x)
        for b, blk in enumerate(self.blocks):
            j = b % 12
            y[b * size:(b + 1) * size] = (out[blk["species"], :, j, :, 0, 0].T / blk["FM"]).reshape(-1)
        return y


if __name__ == "__main__":
    res = []
    for scheme in ("sbp_4_1", "sbp_4_2"):
        for ns, model in ((19, "es"), (18, "em")):
            p = Prod(scheme, ns, model=model)
            r = dict(scheme=scheme, ns=ns, model=model, dim=int(p.act.sum()), **p.checks(),
                     mirror_offset=p.mirror_offset(),
                     cut_or_dropped=int(sum((~b["act"]).sum() for b in p.blocks)))
            res.append(r)
            print(json.dumps({k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in r.items()}))
            sys.stdout.flush()
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prod.json"), "w"), indent=1, default=float)
