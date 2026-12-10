"""Exact properties of the production SBP orbit (sbp_parallel_rhs) at the Fourier origin.

Benchmark circular geometry, 32x12 rectangular velocity grid, fields zero, no damping.
Charge, current, mass and S come from Prod(merge="fixed") on the same rectangle; the
mass is checked against the production metric. Reports energy skewness, Maxwellian
stationarity, local continuity, and the cost of keeping this orbit under the constraint:
(i) E_parallel multiplier alone (constraint drift) and (ii) energy-orthogonal projection,
which conserves energy but needs a velocity-constant charge source.
Run: PYTHONPATH=<repo>:. JAX_PLATFORMS=cpu python real_orbit.py
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

from collisions_spike import emit
from gyaradax.operators.precompute import linear_precompute
from gyaradax.operators.sbp_parallel import sbp_parallel_rhs
from prod import Prod

jax.config.update("jax_enable_x64", True)


def production_operator(p):
    pre = linear_precompute(p.geom, p.params)
    assert abs(float(np.asarray(pre["ky_b"]).ravel()[0])) == 0
    ns, nv, size = p.ns, p.nv, p.ns * p.nv
    nmu = len(np.asarray(p.geom["mugr"]))
    fm = np.stack([blk["FM"] for blk in p.blocks])            # (block, s, v)
    species = np.array([blk["species"] for blk in p.blocks])
    mu_index = np.arange(len(p.blocks)) % nmu
    zero = jnp.zeros((ns, 1, 2))
    metric = np.asarray(pre["sbp"]["mass"] * pre["sbp"]["norm"])

    def to_f(x):
        xb = x.reshape(len(p.blocks), ns, nv) * fm
        f = jnp.zeros((2, nv, nmu, ns, 1, 2))
        return f.at[species, :, mu_index, :, 0, 0].set(jnp.swapaxes(xb, 1, 2))

    @jax.jit
    def apply(x):
        out = sbp_parallel_rhs(to_f(x), zero, None, None, p.params, pre)
        yb = jnp.swapaxes(out[species, :, mu_index, :, 0, 0], 1, 2) / fm
        return yb.reshape(-1)

    # production energy weight on x = f / F_M, same layout as p.Mw
    m = np.broadcast_to(metric, (2, nv, nmu, ns, 1, 2))[species, :, mu_index, :, 0, 0]
    mw = (np.swapaxes(m, 1, 2) * fm**2).reshape(-1)
    return lambda x: np.asarray(apply(jnp.asarray(x))), mw


def run(scheme, ns=19):
    p = Prod(scheme, ns, merge="fixed")
    L, mw = production_operator(p)
    ratio = mw / p.Mw
    rng = np.random.default_rng(0)
    G, Minv, S = p.G, p.Minv, p.S
    Ga = G * np.sqrt(Minv)[None]
    gram = np.linalg.pinv(Ga @ Ga.T, rcond=1e-13)

    def project(x):
        return x - Minv * (G.T @ (gram @ (G @ x)))

    skew = cont = drift = source = source_species = 0.0
    for _ in range(6):
        x, y = rng.normal(size=len(mw)), rng.normal(size=len(mw))
        Lx, Ly = L(x), L(y)
        skew = max(skew, abs(y @ (mw * Lx) + x @ (mw * Ly)) / (np.sqrt(mw @ y**2) * np.sqrt(mw @ Lx**2)))
        lhs, rhs = p.Q @ Lx, -(S @ (p.A @ x))
        cont = max(cont, np.abs(lhs - rhs).max() / np.abs(rhs).max())
        # constrained state, E_parallel multiplier only
        xc = project(x)
        Lc = L(xc)
        R = p.A @ (Minv * (p.Mw * Lc))
        e = S @ (p.Epinv @ (S.T @ R))
        xdot = Lc + Minv * (p.Fa @ e)
        drift = max(drift, np.abs(p.Q @ xdot).max() / np.abs(p.Q @ np.abs(xdot)).max())
        # energy-orthogonal projection: split the correction into charge and current parts
        lam = gram @ (G @ Lc)
        corr_q = Minv * (G[:ns].T @ lam[:ns])
        source = max(source, np.sqrt(p.Mw @ corr_q**2) / np.sqrt(p.Mw @ Lc**2))
        # particle source per species and cell relative to the local particle flux divergence
        n = len(mw) // 2
        dens = lambda z, sp: np.bincount(np.tile(np.repeat(np.arange(ns), p.nv), len(p.blocks) // 2),
                                         weights=(p.Mw * z)[sp * n:(sp + 1) * n], minlength=ns)
        for sp in range(2):
            src, flux = dens(corr_q, sp), dens(Lc, sp)
            source_species = max(source_species, np.abs(src).max() / np.abs(flux).max())
    maxwell = np.abs(L(np.ones(len(mw)))).max() / np.abs(L(rng.normal(size=len(mw)))).max()
    emit(scheme=scheme, ns=ns, metric_ratio_spread=float(ratio.max() / ratio.min() - 1),
         energy_skew=skew, maxwellian=float(maxwell), continuity_defect=cont,
         multiplier_only_charge_drift=drift, projection_charge_source=source,
         projection_species_source_over_flux=source_species)


if __name__ == "__main__":
    for scheme in ("sbp_4_1", "sbp_4_2"):
        run(scheme)


def smooth_and_edge(scheme, ns=19):
    """Same defects on a smooth state, and where the Maxwellian residual sits."""
    p = Prod(scheme, ns, merge="fixed")
    L, mw = production_operator(p)
    nb, nv = len(p.blocks), p.nv
    s = (np.arange(ns) + 0.5) / ns
    mu = np.array([blk["mu"] for blk in p.blocks])
    sp = np.array([blk["species"] for blk in p.blocks])
    V = p.v[None, None, :]
    x = ((1 + 0.3 * np.cos(2 * np.pi * s))[None, :, None] * (V + 0.4 * (V**2 - 2 * mu[:, None, None]))
         * np.exp(-V**2 / 4) * np.where(sp == 0, 1.0, -0.5)[:, None, None]).reshape(-1)
    Lx = L(x)
    lhs, rhs = p.Q @ Lx, -(p.S @ (p.A @ x))
    r1 = L(np.ones(len(mw)))
    edge = (np.abs(np.broadcast_to(V, (nb, ns, nv))) > 2.5).reshape(-1)
    en = lambda z, sel=slice(None): np.sqrt(mw[sel] @ z[sel] ** 2)
    emit(scheme=scheme, smooth_continuity_defect=float(np.abs(lhs - rhs).max() / np.abs(rhs).max()),
         maxwellian_energy_norm_vs_smooth_rate=float(en(r1) / en(Lx)),
         maxwellian_residual_fraction_beyond_v2p5=float(en(r1, edge) / en(r1)))


if __name__ == "__main__":
    for scheme in ("sbp_4_1", "sbp_4_2"):
        smooth_and_edge(scheme)
