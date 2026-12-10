"""Constrained origin with adiabatic electrons: ions only, field from the code's own solve.

h = H x = x + (Z/T) phi(x), phi from gyaradax calculate_phi_adiabatic at kx = ky = 0
(c = code F_M / prototype F_M). Orbit M dx/dt = K H x with the mixed-flux K, no multiplier.
Energy x^T M H x / 2; total charge conserved through 1^T S = 0. Dissipation -P^T D P H x
with the cell-local charge projection P, ion self collisions (corner form) -D H x.
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python adiabatic.py
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from collisions_spike import emit
from corner_collisions import cell_blocks
from gyaradax.operators.poisson import calculate_phi_adiabatic, precompute_phi_adiabatic
from gyaradax.operators.precompute import linear_precompute
from prod import TMP, Prod

jax.config.update("jax_enable_x64", True)


class Adiabatic:
    def __init__(self, scheme, ns, tmp_e=1.72, disp_par=1.0, disp_vp=0.2, collisions=True, field="code", pair_temps=None):
        self.field, self.tmp_e, self.pair_temps = field, tmp_e, pair_temps
        p = Prod(scheme, ns, merge="half")
        self.p, self.ns, self.nv = p, ns, p.nv
        mu = np.asarray(p.geom["mugr"])
        self.nmu = len(mu)
        n = len(p.Mw) // 2
        self.n = n
        self.Mw, self.act = p.Mw[:n], p.act[:n]
        self.Minv = p.Minv[:n]
        self.K = p.Kx[:n, :n]
        self.Q = p.Q[:, :n].toarray()
        self.S = p.S
        params = replace(p.params, adiabatic_electrons=True, mas=jnp.ones(1), signz=jnp.ones(1),
                         tmp=jnp.ones(1), de=jnp.ones(1), vthrat=jnp.ones(1), rlt=jnp.zeros(1),
                         rln=jnp.zeros(1), tmp_e=tmp_e, de_e=1.0)
        self.weights = precompute_phi_adiabatic(p.geom, params)
        pre = linear_precompute(p.geom, params)
        fmax = np.asarray(pre["fmaxwl"]).reshape(-1)
        self.FM = np.stack([blk["FM"] for blk in p.blocks[:self.nmu]])          # (mu, s, v)
        ratio = np.asarray(pre["fmaxwl"])[..., 0, 0] if np.asarray(pre["fmaxwl"]).ndim >= 5 else None
        self.c = float(np.ravel(fmax)[0] / np.ravel(np.exp(-np.asarray(p.geom["vpgr"])[0] ** 2
                                                            - 2 * mu[0] * p.B[0]))[0]) if ratio is None else None
        if self.c is None:
            f5 = np.asarray(pre["fmaxwl"]).reshape(-1, len(p.v), self.nmu, ns)[0]
            self.c = float(f5[0, 0, 0] / self.FM[0, 0, 0])
            assert np.allclose(np.transpose(f5, (1, 2, 0)) / self.FM, self.c, rtol=1e-12)
        self.cells = np.tile(np.repeat(np.arange(ns), self.nv), self.nmu)
        self.build_dissipation(disp_par, disp_vp)
        self.D = self.Ddiss
        if collisions:
            self.D = self.D + self.collision_matrix()

    def phi(self, x):
        if self.field == "theta":
            vol = np.asarray(self.p.N) / (np.abs(np.asarray(self.p.geom["ffun"]).ravel()) * self.p.B)
            rho = self.c * (self.Q @ x) / vol
            return self.tmp_e * (rho - (vol @ rho) / vol.sum())
        f = (x.reshape(self.nmu, self.ns, self.nv) * self.FM * self.c)
        df = jnp.zeros((self.nv, self.nmu, self.ns, 1, 2), dtype=complex)
        df = df.at[:, :, :, 0, 0].set(jnp.transpose(f, (2, 0, 1)))
        return np.real(np.asarray(calculate_phi_adiabatic(df, *self.weights))[:, 0, 0])

    def h(self, x):
        return x + self.phi(x)[self.cells] * self.act

    def build_dissipation(self, disp_par, disp_vp):
        p, ns, nv, n = self.p, self.ns, self.nv, self.n
        rows = []
        D0 = sp.lil_matrix((n, n)); Dv = sp.lil_matrix((n, n))
        dv = float(np.asarray(p.geom["intvp"]).ravel()[0])
        J = 1 / np.abs(np.asarray(p.geom["ffun"]).ravel())
        for j, blk in enumerate(p.blocks[:self.nmu]):
            off = j * ns * nv
            node = lambda i, k: off + i * nv + k
            cb = np.asarray(p.geom["intmu"]).ravel()[j]
            act, FM, th = blk["act"], blk["FM"], blk["theta"]
            for i in range(ns):
                for k in np.flatnonzero(act[i]):
                    g = disp_par / 12 * cb * dv * th[i, k] * abs(p.v[k]) / FM[i, k]
                    r = {}
                    for jj, wt in (((i - 1) % ns, 1.0), (i, -2.0), ((i + 1) % ns, 1.0)):
                        if act[jj, k]:
                            r[node(jj, k)] = r.get(node(jj, k), 0) + wt * FM[jj, k]
                    for a, va in r.items():
                        for b_, vb in r.items():
                            D0[a, b_] += g * va * vb
                idx = np.flatnonzero(act[i])
                for k in idx[1:-1]:
                    kv = disp_vp / 12 * cb * p.N[i] * J[i] * dv * FM[i, k]
                    loc = [node(i, k - 1), node(i, k), node(i, k + 1)]
                    for a, va in zip(loc, (1, -2, 1)):
                        for b_, vb in zip(loc, (1, -2, 1)):
                            Dv[a, b_] += kv * va * vb
        U = np.zeros((n, ns))
        U[np.arange(n), self.cells] = self.act
        Mw = self.Mw
        P = np.eye(n) - U @ np.linalg.solve(U.T @ (Mw[:, None] * U), U.T * Mw)
        self.U, self.P = U, P
        self.Ddiss = P.T @ D0.toarray() @ P + Dv.toarray()

    def collision_matrix(self):
        out = np.zeros((self.n, self.n))
        temps = TMP if self.pair_temps is None else self.pair_temps
        worst = 0.0
        for species, i, labels, ds, dp, mass, vp, en, scale in cell_blocks(self.p, temps, True):
            if species == 0:
                d = ds + dp if self.pair_temps is not None else ds
                out[np.ix_(labels, labels)] += scale * d
                r = d / np.sqrt(mass[:, None] * mass[None, :])
                worst = max(worst, -np.linalg.eigvalsh((r + r.T) / 2).min())
        self.growth_bound = worst
        return out

    def rhs(self, x, dissipative=True):
        hx = self.h(x)
        r = self.K @ hx
        if dissipative:
            r = r - self.D @ hx
        return self.Minv * r

    def energy(self, x):
        return x @ (self.Mw * self.h(x)) / 2


def run(scheme, ns, field="code", pair_temps=None, label="self"):
    a = Adiabatic(scheme, ns, field=field, pair_temps=pair_temps)
    rng = np.random.default_rng(0)
    act = a.act
    total = a.Q.sum(axis=0)
    def neutral(x):
        x = x * act
        return x - (total @ x) / (total @ (a.Minv * total)) * a.Minv * total
    sym = cons = qtot = erate = 0.0
    for _ in range(6):
        x, y = neutral(rng.normal(size=a.n)), neutral(rng.normal(size=a.n))
        sym = max(sym, abs(y @ (a.Mw * a.h(x)) - x @ (a.Mw * a.h(y))) / abs(x @ (a.Mw * a.h(x))))
        e0 = a.rhs(x, dissipative=False)
        cons = max(cons, abs(x @ (a.Mw * a.h(e0)) + e0 @ (a.Mw * a.h(x))) / 2
                   / (np.sqrt(x @ (a.Mw * a.h(x))) * np.sqrt(e0 @ (a.Mw * a.h(e0)))))
        full = a.rhs(x)
        qtot = max(qtot, abs(total @ full) / np.abs(a.Q @ full).max())
        hx = a.h(x)
        erate = max(erate, abs(x @ (a.Mw * a.h(full)) + hx @ (a.D @ hx)) / abs(hx @ (a.D @ hx)))
    # field consistency with modified Boltzmann on the neutral set
    x = neutral(rng.normal(size=a.n))
    vol = np.asarray(a.p.N) / (np.abs(np.asarray(a.p.geom["ffun"]).ravel()) * a.p.B)
    rho = (a.Q @ x) / vol * a.c
    phi = a.phi(x)
    boltz = np.abs(phi - 1.72 * rho).max() / np.abs(phi).max()
    hmin = np.inf
    # stepping without projection
    L = lambda z: a.rhs(z)
    root = np.sqrt(a.Minv)
    yv = rng.normal(size=a.n) * act
    for _ in range(60):
        z = root * (a.K @ a.h(root * yv) - a.D @ a.h(root * yv)); lam = np.linalg.norm(z) / np.linalg.norm(yv); yv = z / np.linalg.norm(z)
    dt = 2.0 / lam
    x = neutral(rng.normal(size=a.n))
    E0 = E = a.energy(x)
    up = drift = 0.0
    for _ in range(300):
        k1 = L(x); k2 = L(x + dt / 2 * k1); k3 = L(x + dt / 2 * k2); k4 = L(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        En = a.energy(x); up = max(up, (En - E) / E0); E = En
        drift = max(drift, abs(total @ x) / np.abs(a.Q @ x).max())
    emit(scheme=scheme, ns=ns, field=field, collisions=label, growth_bound=float(max(a.growth_bound, 0.0)), metric_symmetry=sym, orbit_energy_skew=cons, total_charge_rate=qtot,
         energy_rate_equals_minus_hDh=erate, phi_vs_modified_boltzmann=float(boltz),
         dt=dt, steps=300, energy_increase=up, energy_ratio=E / E0, total_charge_drift=drift)


if __name__ == "__main__":
    for scheme in ("sbp_4_1", "sbp_4_2"):
        for ns in (18, 19):
            for temps, label in ((np.ones(2), "self+pair equal T"), (TMP, "self+pair T_e/T_i=1.72")):
                run(scheme, ns, "theta", temps, label)
