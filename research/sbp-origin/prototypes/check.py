"""Independent dense check of the mixed-flux origin orbit, fixed-V box versus energy box.

One species, one mu, electrostatic, periodic origin chain. Works in hhat = f/F_M with
energy weight m = N w J F_M, J = 1/|F|, current weight a = w v F_M, F_M = exp(-v^2-2 mu B).
Continuum target: J F_M d_t hhat = -v F_M d_s hhat + mu B' F_M d_v hhat.
Run: PYTHONPATH=<repo> JAX_PLATFORMS=cpu python check.py
"""

import os
import json
import sys

import numpy as np

from gyaradax.operators.sbp_parallel import _boundary_rows, _derivative, block_weights


def periodic_sbp(scheme, ns):
    rows, trace = _boundary_rows(scheme)
    ds = 1.0 / ns
    norm = ds * block_weights(scheme, ns)
    sbp = {"boundary_rows": rows, "trace": trace, "minus": np.zeros((1, 1), int),
           "plus": np.zeros((1, 1), int), "norm": norm[:, None, None]}
    eye = np.eye(ns).reshape(ns, ns, 1, 1)
    D = np.asarray(_derivative(eye, sbp))[:, :, 0, 0].T
    S = norm[:, None] * D
    return S, norm, (np.arange(ns) + 0.5) * ds


def primitive_ops(a):
    """Second-order skew C with row sums a, from the face primitive H_k = sum_{l<=k} a_l."""
    H = np.cumsum(a)
    C = np.diag(H[:-1], 1)
    return C - C.T, H


class Case:
    def __init__(self, scheme, ns, nv, box, mu=0.6, V=3.0, eps=0.18, merge=True):
        self.merge = merge
        self.S, self.N, s = periodic_sbp(scheme, ns)
        self.B = 1.0 - eps * np.cos(2 * np.pi * s)
        self.J = 1.0 / (1.0 + 0.1 * np.cos(2 * np.pi * s + 0.4))
        dv = 2 * V / nv
        self.v = -V + (np.arange(nv) + 0.5) * dv
        self.dv, self.mu, self.V, self.ns, self.nv = dv, mu, V, ns, nv
        self.FM = np.exp(-self.v[None] ** 2 - 2 * mu * self.B[:, None])
        # infinite-grid current weights, used for the unmodified primitive
        self.a_inf = dv * self.v[None] * self.FM
        self.theta = np.ones((ns, nv)) if box == "fixed" else self.energy_weights()
        self.a = self.theta * self.a_inf
        self.m = self.N[:, None] * self.J[:, None] * dv * self.theta * self.FM
        self.active = self.theta > 0
        self.build()

    def tail(self, i, V):
        """Sum of infinite-grid a below -V for cell i (nodes outside the grid included)."""
        k = np.arange(1, 400)
        vext = -self.V - (k - 0.5) * self.dv
        out = np.sum(self.dv * vext * np.exp(-vext**2 - 2 * self.mu * self.B[i]))
        return out + np.sum(self.a_inf[i][self.v < -V])

    def energy_weights(self):
        """Cut-cell weights making the lower tail identical in every cell (exact offset match)."""
        Bmin = self.B.min()
        ref = self.tail(int(np.argmin(self.B)), self.V)
        theta = np.zeros((self.ns, self.nv))
        for i in range(self.ns):
            Vi = np.sqrt(self.V**2 - 2 * self.mu * (self.B[i] - Bmin))
            for e in range(self.nv // 2):
                below = self.tail(i, -self.v[e] + 1e-12)  # strictly below node e
                t = 1.0 - (ref - below) / self.a_inf[i, e]
                if 0.0 <= t <= 1.0:
                    theta[i, e + 1:self.nv - 1 - e] = 1.0
                    theta[i, e] = theta[i, self.nv - 1 - e] = t
                    if self.merge:
                        # always merge the cut node into its inner neighbour: the lower tail,
                        # hence the offset, is unchanged and no weight falls below one
                        extra = t * self.a_inf[i, e] / self.a_inf[i, e + 1]
                        theta[i, e] = theta[i, self.nv - 1 - e] = 0.0
                        theta[i, e + 1] = theta[i, self.nv - 2 - e] = 1.0 + extra
                    break
            else:
                raise RuntimeError(f"no cut weight for cell {i}, V_i={Vi}")
        return theta

    def build(self):
        ns, nv = self.ns, self.nv
        C = [primitive_ops(self.a[i])[0] for i in range(ns)]
        self.C = C
        K = np.zeros((ns, nv, ns, nv))
        for i in range(ns):
            for j in range(ns):
                if i == j or self.S[i, j] == 0:
                    continue
                # build the block for the smaller box as output, transpose otherwise
                small, big = (i, j) if self.active[i].sum() <= self.active[j].sum() else (j, i)
                X = np.diag((self.a[small] + self.a[big]) / 2) + (C[small] - C[big]) / 2
                X = self.fold(X, self.active[small])
                K[i, :, j, :] = -self.S[i, j] * (X if small == i else X.T)
        self.K = K.reshape(ns * nv, ns * nv)
        self.L = self.K / self.m.reshape(-1)[:, None].clip(1e-300)

    def fold(self, X, act):
        """Move rows outside the output box onto the outermost active row on the same side.

        Each such row has zero sum, so the move keeps both margins of X.
        """
        X = X.copy()
        idx = np.flatnonzero(act)
        lo, hi = idx.min(), idx.max()
        for k in np.flatnonzero(~act):
            X[lo if k < lo else hi] += X[k]
            X[k] = 0
        return X

    def checks(self):
        ns, nv, K, S = self.ns, self.nv, self.K, self.S
        act = self.active.reshape(-1)
        Ka = K[np.ix_(act, act)]
        scale = np.abs(Ka).max()
        skew = np.abs(Ka + Ka.T).max() / scale
        # continuity: sum over output velocity of K equals -S applied to current
        Kr = K.reshape(ns, nv, ns * nv).sum(1)
        A = np.zeros((ns, ns * nv))
        for j in range(ns):
            A[j, j * nv:(j + 1) * nv] = self.a[j]
        cont = np.abs(Kr + S @ A).max() / max(np.abs(Kr).max(), np.abs(S @ A).max())
        maxwell = np.abs(K @ act.astype(float)).max() / scale
        phi = np.sin(2 * np.pi * np.arange(ns) / ns) + 0.3
        force = K @ np.repeat(phi, nv)
        force_ref = -(self.a * (S @ phi)[:, None]).reshape(-1)
        force_err = np.abs(force - force_ref).max() / np.abs(force_ref).max()
        const_force = np.abs(K @ np.ones(ns * nv)).max() / scale
        leak = np.abs(K[~act]).max() if (~act).any() else 0.0
        return dict(skew=skew, continuity=cont, maxwell=maxwell, force_adjoint=force_err,
                    constant_potential=const_force, rows_outside_box=leak)

    def mirror_offset(self):
        """Interior (C_i - C_j) minus its unmodified value from the infinite-grid primitive."""
        worst, ref = 0.0, 0.0
        for i in range(self.ns):
            for j in range(self.ns):
                if i == j or self.S[i, j] == 0:
                    continue
                full = (self.theta[i] == 1) & (self.theta[j] == 1)
                inner = full & np.roll(full, 1) & np.roll(full, -1)
                inner[[0, -1]] = False
                Hi = self.tail(i, self.V) + np.cumsum(self.a_inf[i])
                Hj = self.tail(j, self.V) + np.cumsum(self.a_inf[j])
                Ci = np.diag(Hi[:-1], 1); Ci = Ci - Ci.T
                Cj = np.diag(Hj[:-1], 1); Cj = Cj - Cj.T
                d = (self.C[i] - self.C[j]) - (Ci - Cj)
                rows = np.flatnonzero(inner)
                worst = max(worst, np.abs(d[rows][:, rows]).max(initial=0))
                ref = max(ref, np.abs((Ci - Cj)[rows][:, rows]).max(initial=0))
        return worst / ref

    def equilibrium(self):
        """Residual of hhat = energy, an exact continuum invariant, relative to the orbit scale."""
        E = (self.v[None] ** 2 + 2 * self.mu * self.B[:, None]) * self.active
        act = self.active.reshape(-1)
        r = (self.L @ E.reshape(-1))[act]
        mag = (np.abs(self.L[np.ix_(act, act)]) @ np.abs(E.reshape(-1)[act]))
        return float(np.abs(r).max() / mag.max())



if __name__ == "__main__":
    rows = []
    for scheme in ("sbp_4_1", "sbp_4_2"):
        for ns, nv in ((16, 16), (16, 32), (32, 32)):
            for box, merge in (("fixed", False), ("energy", False), ("energy", True)):
                c = Case(scheme, ns, nv, box, merge=merge)
                r = dict(scheme=scheme, ns=ns, nv=nv, box=box, merge=merge, **c.checks(),
                         mirror_offset=c.mirror_offset(), energy_invariant=c.equilibrium(),
                         dropped_nodes=int((~c.active).sum()),
                         cut_nodes=int(((c.theta > 0) & (c.theta < 1)).sum()))
                rows.append(r)
                print(json.dumps({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()}))
                sys.stdout.flush()
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1)
