"""Independent checks of the gyrotropic Landau prototype (research/sbp-origin/prototypes/landau.py).

a) assembled K against a direct double sum over corner pairs with explicit 3D vectors,
b) symmetry, positive semidefiniteness, null space and conservation,
c) monotone free-energy decay under exact and RK4 time stepping,
d) analytic initial rates, recomputed here by Monte Carlo over the two Maxwellians,
e) the 32 x 12 grid on the production box (3 v_th = 4.243 sigma) against the 6 sigma box of the notes.
Usage: t5_landau.py CODE
"""
import json
import sys

import numpy as np
from scipy.linalg import eigh, expm

code = sys.argv[1]
sys.path.insert(0, code + "/research/sbp-origin/prototypes")
sys.path.insert(0, code + "/research/sbp-origin/validation")
from landau import assemble, species_grid


def grid(mass, nv, nr, extent, cut=0.0):
    end = extent / np.sqrt(mass)
    v = (2 * (np.arange(nv) + 0.5) / nv - 1) * end
    r = (np.arange(nr) + 0.5) / nr * end
    edge = np.sqrt(np.maximum(0, end**2 - cut * r * r))
    dv = 2 * end / nv
    width = np.minimum(v[:, None] + dv / 2, edge) - np.maximum(v[:, None] - dv / 2, -edge)
    return species_grid(mass, 1, v, r, np.clip(width / dv, 0, 1))


def direct_form(species, coupling, angles, g, h):
    """g^T K h as 1/2 sum_ab Gamma_ab sum over corner pairs and angles of d(g)^T U_eps d(h)."""
    off = np.r_[0, np.cumsum([len(s.v) for s in species])]
    total = 0.0
    corners = []
    for k, s in enumerate(species):
        gz, gr = (np.asarray(m @ g[off[k]:off[k + 1]]) for m in s.gradient)
        hz, hr = (np.asarray(m @ h[off[k]:off[k + 1]]) for m in s.gradient)
        corners.append((s.ring_v[s.ring_index], s.ring_r[s.ring_index], s.corner_weight, gz, gr, hz, hr, s.width))
    for a in range(len(species)):
        for b in range(len(species)):
            if coupling[a][b] == 0:
                continue
            za, ra, wa, gza, gra, hza, hra, wda = corners[a]
            zb, rb, wb, gzb, grb, hzb, hrb, wdb = corners[b]
            eps = min(wda, wdb) / 2
            acc = 0.0
            for th in (np.arange(angles) + 0.5) * np.pi / angles:
                c, s_ = np.cos(th), np.sin(th)
                # frame: x along r_a, ring b rotated by theta; average of +theta and -theta
                for sign in (1, -1):
                    wvec = np.stack([ra[:, None] - rb[None] * c, -sign * rb[None] * s_ + 0 * ra[:, None],
                                     za[:, None] - zb[None]], -1)
                    def d(gz_a, gr_a, gz_b, gr_b):
                        return np.stack([gr_a[:, None] - gr_b[None] * c, -sign * gr_b[None] * s_ + 0 * gr_a[:, None],
                                         gz_a[:, None] - gz_b[None]], -1)
                    dg, dh = d(gza, gra, gzb, grb), d(hza, hra, hzb, hrb)
                    w2 = (wvec**2).sum(-1)
                    form = (w2 * (dg * dh).sum(-1) - (dg * wvec).sum(-1) * (dh * wvec).sum(-1)) / np.maximum(w2, eps**2) ** 1.5
                    acc += 0.5 * (wa[:, None] * wb[None] * form).sum() / angles
            total += 0.5 * coupling[a][b] * acc
    return total


out = {}
rng = np.random.default_rng(0)
# a) assembly against the direct sum, with a cut domain and unequal masses
sp = [grid(1.0, 8, 4, 5.0, cut=0.3), grid(7.0, 10, 5, 5.0)]
cpl = [[1.0, 0.7], [0.7, 1.3]]
K = assemble(sp, cpl, angles=6)
n = K.shape[0]
errs = []
for _ in range(4):
    g, h = rng.normal(size=n), rng.normal(size=n)
    ref = direct_form(sp, cpl, 6, g, h)
    errs.append(abs(g @ K @ h - ref) / abs(ref))
out["a_assembly_vs_direct_sum_rel"] = max(errs)

# b) structure
for label, ratio, nv, nr in (("ratio 0.01", 0.01, 16, 8), ("ratio 0.000272", 0.000272, 24, 12)):
    sp = [grid(1.0, nv, nr, 6.0), grid(1 / ratio, nv, nr, 6.0)]
    K = assemble(sp, [[1, 1], [1, 1]], 16)
    e, i = sp
    wgt = np.r_[e.weight, i.weight]
    root = np.sqrt(wgt)
    A = K / root[:, None] / root
    ev = np.linalg.eigvalsh(A)
    ne = len(e.v)
    inv = {
        "density_e": np.r_[np.ones(ne), np.zeros(len(i.v))],
        "density_i": np.r_[np.zeros(ne), np.ones(len(i.v))],
        "momentum": np.r_[e.mass * e.v, i.mass * i.v],
        "energy": np.r_[e.mass * (e.v**2 + e.r**2) / 2, i.mass * (i.v**2 + i.r**2) / 2],
        "momentum_e_only": np.r_[e.mass * e.v, 0 * i.v],
        "energy_e_only": np.r_[e.mass * (e.v**2 + e.r**2) / 2, 0 * i.v],
    }
    row = dict(n=len(wgt), symmetry=float(np.abs(K - K.T).max() / np.abs(K).max()),
               min_eig_over_max=float(ev[0] / ev[-1]), fifth_eig_over_max=float(ev[4] / ev[-1]),
               spectral_radius=float(ev[-1]))
    for k, x in inv.items():
        row["K_" + k] = float(np.abs(K @ x).max() / (np.abs(K) @ np.abs(x)).max())
    # c) decay of free energy, exact propagator and RK4 at 0.9 * 2.785 / rho
    h0 = rng.normal(size=len(wgt))
    y0 = root * h0
    w, V = eigh(A)
    en0 = y0 @ y0
    ts = np.array([0.0, 0.01, 0.1, 1.0, 10.0, 100.0]) / ev[-1] * 50
    ens = [float(((V.T @ y0) * np.exp(-w * t)) @ ((V.T @ y0) * np.exp(-w * t)) / en0) for t in ts]
    row["exact_energy_monotone"] = bool(np.all(np.diff(ens) <= 1e-14))
    dt = 0.9 * 2.785 / ev[-1]
    y, e_prev, mono, drift = y0.copy(), en0, True, 0.0
    cons = np.column_stack([root * inv[k] for k in ("density_e", "density_i", "momentum", "energy")])
    c0 = cons.T @ y0
    for _ in range(400):
        k1 = -A @ y; k2 = -A @ (y + dt / 2 * k1); k3 = -A @ (y + dt / 2 * k2); k4 = -A @ (y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        mono &= bool(y @ y <= e_prev * (1 + 1e-13)); e_prev = y @ y
    row["rk4_energy_monotone"] = mono
    row["rk4_invariant_drift"] = float(np.abs(cons.T @ y - c0).max() / np.abs(cons.T @ np.abs(y0)).max())
    row["rk4_energy_ratio"] = float(e_prev / en0)
    out["b_" + label] = row

# d) analytic rates by monte carlo
m_e, m_i = 1.0, 5.0
N = 4_000_000
ve = rng.normal(size=(N, 3)) / np.sqrt(m_e)
vi = rng.normal(size=(N, 3)) / np.sqrt(m_i)
w = ve - vi
wn = np.linalg.norm(w, axis=1)
Uzz = (wn**2 - w[:, 2] ** 2) / wn**3
vUv = ((ve**2).sum(1) * wn**2 - (ve * w).sum(1) ** 2) / wn**3
s_ = np.sqrt(1 / m_e + 1 / m_i)
D = (2 / 3) * np.sqrt(2 / np.pi) / s_
out["d_drag_mc_over_formula"] = float(Uzz.mean() / D)
out["d_energy_mc_over_formula"] = float(vUv.mean() / (3 * D / (m_e + m_i)))
v2 = rng.normal(size=(N, 3)) / np.sqrt(m_e)
w = ve - v2
wn = np.linalg.norm(w, axis=1)
dd = w * np.array([-1, -1, 2])
iso = 0.5 * (((dd**2).sum(1) * wn**2 - (dd * w).sum(1) ** 2) / wn**3).mean()
out["d_isotropization_mc_over_formula"] = float(iso / (12 / (5 * np.sqrt(np.pi * m_e))))
out["d_mc_standard_error_rel"] = float(1 / np.sqrt(N) * 2)

# e) box extent: 6 sigma (notes) against 3 v_th = 4.2426 sigma (gyaradax production box), 32 x 12
from landau_rates import run
for label, extent in (("6sigma", 6.0), ("3vth", 3 * np.sqrt(2))):
    r = run(32, 12, 0.000272, extent, 32, 0)
    out["e_32x12_" + label] = {k: r[k] for k in ("electron_drag_over_theory", "energy_exchange_over_theory",
                                                  "self_isotropization_over_theory", "conductivity", "thermal_force",
                                                  "spectral_radius", "first_damped_eigenvalue")}
print(json.dumps(out, indent=1))
