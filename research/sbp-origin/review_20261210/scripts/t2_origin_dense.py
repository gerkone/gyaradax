"""Dense generator of the constrained origin (kx = ky = 0) from the branch code, on TEST grids.

Builds L with d x / dt = L x, x = f / F_M on active nodes, by applying origin_rate to unit vectors.
Checks conservation, constraint invariance, energy rate, spectrum. Usage: t2_origin_dense.py CODE
"""
import json
import sys
from dataclasses import replace

import numpy as np

code = sys.argv[1]
sys.path[:0] = [code, code + "/scripts/validation"]
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from omegaconf import OmegaConf

from gyaradax import interop
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.interop import config_from_case
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.sbp_origin import origin_rate, project_origin
from gyaradax.solver.driver import _ensure_species_arrays

FULL = dict(coll_pitch_angle=True, coll_en_scatter=True, coll_friction=True,
            coll_mom_conservation=True, coll_ene_conservation=True)
TP = dict(coll_pitch_angle=True, coll_en_scatter=True, coll_friction=True,
          coll_mom_conservation=False, coll_ene_conservation=False)
PITCH = dict(coll_pitch_angle=True, coll_en_scatter=False, coll_friction=False,
             coll_mom_conservation=False, coll_ene_conservation=False)


def setup(scheme, ns, kinetic, eps, te=1.0, me=0.04, beta=0.0, bpar=False, coll=None, disp=0.0,
          nv=16, nmu=6, freq=0.05, vmax=3.0):
    sp = [interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0)]
    if kinetic:
        sp.append(interop.Species(mass=me, z=-1.0, temp=te, dens=1.0, rlt=0.0, rln=0.0))
    case = interop.Case(
        name="c", species=tuple(sp), adiabatic=not kinetic, te_ad=te, ne_ad=1.0, model="circ", q=1.4,
        shat=0.8, eps=eps, ns=ns, nvpar=nv, nmu=nmu, vpar_max=vmax, nkx=1, nky=1, kxmax=0.0,
        krhomax=0.0, beta=beta, nlapar=beta > 0, nlbpar=bpar, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=disp, disp_vp=disp, disp_x=0.0, disp_y=0.0))
    config = config_from_case(case)
    config["geometry"].update(Rref=1.0, kxmax=0.0, kymax=0.0)
    cfg = OmegaConf.create(config)
    opts = dict(backend="jax", mixed_precision=False, fused_linear=False, linear_arith="fp64",
                disable_per_ky_norm=True, parallel_closure=scheme, sbp_origin="constrained")
    if coll:
        opts.update(collisions=True, coll_freq_override=True, coll_freq=freq, **coll)
    params = gkparams_from_config(cfg, **opts)
    params = replace(params, n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geom = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geom, stage_coefficients(geom, params)


def generator(params, o):
    """Dense L on active nodes and the index of active nodes."""
    fm, mass = np.asarray(o["fm"]), np.asarray(o["mass"])
    act = mass > 0
    idx = np.flatnonzero(act.ravel())
    n = len(idx)
    fmj = jnp.asarray(fm)

    def rate(xflat):
        x = jnp.zeros(fm.size).at[idx].set(xflat).reshape(fm.shape)
        df = (fmj * x)[..., None, None]
        r = origin_rate(df, params, o)[..., 0, 0]
        return (r / fmj).ravel()[idx]

    L = np.asarray(jax.jit(jax.vmap(rate))(jnp.eye(n))).T
    return L, idx, act


def analyse(label, scheme, ns, kinetic, eps, **kw):
    params, geom, pre = setup(scheme, ns, kinetic, eps, **kw)
    o = pre["sbp"]["origin"]
    L, idx, act = generator(params, o)
    n = len(idx)
    fm, mass, cur = (np.asarray(o[k]) for k in ("fm", "mass", "current"))
    u = np.broadcast_to(np.asarray(o["u"]), fm.shape)
    S = np.asarray(o["s"])
    shp = fm.shape
    nsp = shp[0] if kinetic else 1
    cell = np.broadcast_to(np.arange(ns), shp).ravel()[idx]
    spec = (np.broadcast_to(np.arange(nsp).reshape(-1, 1, 1, 1), shp) if kinetic else np.zeros(shp, int)).ravel()[idx]
    m, a, uu = mass.ravel()[idx], cur.ravel()[idx], u.ravel()[idx]
    v = np.broadcast_to(np.asarray(geom["vpgr"]).reshape(-1, 1, 1), shp[-3:])
    mu = np.broadcast_to(np.asarray(geom["mugr"]).reshape(1, -1, 1), shp[-3:])
    bn = np.broadcast_to(np.asarray(geom["bn"]).reshape(1, 1, -1), shp[-3:])
    en = np.broadcast_to(v**2 + 2 * mu * bn, shp).ravel()[idx]
    vv = np.broadcast_to(v, shp).ravel()[idx]
    tmp = np.broadcast_to(np.asarray(params.tmp).reshape(-1, 1, 1, 1) if kinetic else float(params.tmp), shp).ravel()[idx]
    mas = np.broadcast_to(np.asarray(params.mas).reshape(-1, 1, 1, 1) if kinetic else float(params.mas), shp).ravel()[idx]
    vth = np.sqrt(tmp / mas)

    # moment rows: (cell, species) density, cell charge, cell current
    dens = np.zeros((nsp, ns, n))
    flux = np.zeros((nsp, ns, n))
    for k in range(n):
        dens[spec[k], cell[k], k] = m[k]
        flux[spec[k], cell[k], k] = a[k]
    Q = np.einsum("sik,k->ik", dens, uu)       # cell charge (mass units)
    A = np.einsum("sik,k->ik", flux, uu)       # cell current
    # h = H x
    H = np.eye(n)
    if "zeta" in o:
        zeta = np.broadcast_to(np.asarray(o["zeta"]), shp).ravel()[idx]
        pres = np.asarray(o["pressure"]).ravel()[idx]
        kappa = np.asarray(o["kappa"])
        for i in range(ns):
            c = cell == i
            H[np.ix_(c, c)] -= kappa[i] * np.outer(zeta[c], pres[c])
    elif not kinetic:
        te = float(params.tmp if params.tmp_e is None else params.tmp_e)
        charge = (np.asarray(o["charge"]) * fm).ravel()[idx]
        rho = np.zeros((ns, n))
        for k in range(n):
            rho[cell[k], k] = charge[k]
        surf = np.asarray(o["surface"])
        phi = te * (rho - np.outer(np.ones(ns), surf @ rho))
        H = H + uu[:, None] * phi[cell]
    MH = m[:, None] * H
    res = dict(case=label, scheme=scheme, ns=ns, eps=eps, n=n, active_fraction=float(act.mean()),
               **{k: v for k, v in kw.items() if k != "coll"}, coll=bool(kw.get("coll")))
    res["metric_sym"] = float(np.abs(MH - MH.T).max() / np.abs(MH).max())
    res["metric_min_eig"] = float(np.linalg.eigvalsh((MH + MH.T) / 2).min() / m.max())

    # constraint set basis
    if kinetic:
        G = np.vstack([Q, A if kw.get("beta", 0) > 0 else S @ A])
    else:
        G = Q.sum(0, keepdims=True)
    Usvd, sv, Vt = np.linalg.svd(G, full_matrices=True)
    rank = int((sv > 1e-11 * sv[0]).sum())
    Z = Vt[rank:].T                             # orthonormal basis of ker G
    res["constraints_rank"] = rank
    scaleL = np.abs(L).max()
    # invariance of the constraint set
    res["invariance_GLZ"] = float(np.abs(G @ L @ Z).max() / (np.abs(G).max() * scaleL))
    res["hidden_constraint_all_x"] = float(np.abs((S @ A if kinetic and not kw.get("beta", 0) > 0 else (A if kinetic else Q.sum(0, keepdims=True))) @ L).max()
                                           / (np.abs(A).max() * scaleL)) if kinetic else float(np.abs(Q.sum(0) @ L).max() / (np.abs(Q).max() * scaleL))
    # continuity per species and cell on the constraint set: N dn/dt + S Gamma_s(h) = 0
    cont = np.einsum("sik,kl->sil", dens, L) + np.einsum("ij,sjk->sik", S, flux @ H)
    res["continuity_species_cell"] = float(np.abs(cont @ Z).max() / np.abs(np.einsum("ij,sjk->sik", S, flux)).max())
    res["density_total_species"] = float(np.abs(dens.sum(1) @ L @ Z).max() / (np.abs(dens).max() * scaleL))
    # energy rate on the constraint set
    E = Z.T @ (MH.T @ L) @ Z
    sym = (E + E.T) / 2
    ev = np.linalg.eigvalsh(sym)
    nrm = np.abs(Z.T @ (np.abs(MH.T) @ np.abs(L)) @ Z).max()
    res["energy_sym_max_eig"] = float(ev[-1] / np.abs(ev).max()) if np.abs(ev).max() > 1e-14 * nrm else 0.0
    res["energy_sym_min_eig"] = float(ev[0])
    res["energy_sym_abs_over_scale"] = float(np.abs(ev).max() / nrm)
    # linear invariants on the constraint set (relative to |row| |L| scale)
    def rel(row):
        return float(np.abs(row @ L @ Z).max() / (np.abs(row) @ np.abs(L)).max())
    p_s = [m * (spec == s) * mas * vth * vv / tmp for s in range(nsp)]
    e_s = [m * (spec == s) * en for s in range(nsp)]
    res["momentum_total"] = rel(sum(p_s))
    res["momentum_species"] = [rel(p) for p in p_s]
    res["kinenergy_total"] = rel(sum(e_s))
    res["kinenergy_species"] = [rel(e) for e in e_s]
    # equilibria: common temperature perturbation h = E - <E> for every species (charge neutral)
    xT = en - (m * en).sum() / m.sum()
    xT = Z @ (Z.T @ xT)
    res["temperature_pert_rate"] = float(np.sqrt((m * (L @ xT) ** 2).sum() / (m * xT**2).sum()))
    xn = Z @ (Z.T @ np.ones(n))
    res["density_pert_rate"] = float(np.sqrt((m * (L @ xn) ** 2).sum() / max((m * xn**2).sum(), 1e-300)))
    # spectrum on the constraint set
    lam = np.linalg.eigvals(Z.T @ L @ Z)
    res["max_real_eig"] = float(lam.real.max())
    res["spectral_radius"] = float(np.abs(lam).max())
    res["n_zero_modes"] = int((np.abs(lam) < 1e-9 * np.abs(lam).max()).sum())
    # projection: idempotent, onto ker G, M_H-orthogonal
    def proj(xflat):
        x = jnp.zeros(fm.size).at[idx].set(xflat).reshape(fm.shape)
        return (project_origin((jnp.asarray(fm) * x)[..., None, None], params, o)[..., 0, 0] / jnp.asarray(fm)).ravel()[idx]
    Pm = np.asarray(jax.jit(jax.vmap(proj))(jnp.eye(n))).T
    res["proj_idempotent"] = float(np.abs(Pm @ Pm - Pm).max())
    res["proj_constraint"] = float(np.abs(G @ Pm).max() / np.abs(G).max())
    res["proj_identity_on_set"] = float(np.abs(Pm @ Z - Z).max())
    res["proj_energy_orthogonal"] = float(np.abs(MH.T @ Pm - (MH.T @ Pm).T).max() / np.abs(MH).max())
    print(json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    for scheme in ("sbp_4_1", "sbp_4_2"):
        analyse("adiabatic collisionless", scheme, 10, False, 0.19)
        analyse("adiabatic collisionless uniform B", scheme, 10, False, 1e-9)
        analyse("kinetic ES collisionless", scheme, 9, True, 0.19)
        analyse("kinetic ES collisionless uniform B", scheme, 9, True, 1e-9)
        analyse("kinetic ES collisionless Te/Ti 1.72", scheme, 9, True, 0.19, te=1.72)
        analyse("kinetic EM apar collisionless", scheme, 10, True, 0.19, beta=0.01)
        analyse("kinetic EM apar+bpar collisionless", scheme, 10, True, 0.19, beta=0.01, bpar=True)
        analyse("kinetic EM apar+bpar beta 0.5", scheme, 10, True, 0.19, beta=0.5, bpar=True)
        analyse("kinetic ES dissipation", scheme, 9, True, 0.19, disp=1.0)
        analyse("adiabatic dissipation", scheme, 10, False, 0.19, disp=1.0)
        analyse("kinetic ES full collisions equal T uniform B", scheme, 9, True, 1e-9, coll=FULL)
        analyse("kinetic ES full collisions equal T", scheme, 9, True, 0.19, coll=FULL)
        analyse("kinetic ES test-particle collisions equal T", scheme, 9, True, 0.19, coll=TP)
        analyse("kinetic ES pitch only", scheme, 9, True, 0.19, coll=PITCH)
        analyse("kinetic ES full collisions Te/Ti 1.72", scheme, 9, True, 0.19, te=1.72, coll=FULL)
        analyse("kinetic ES full collisions Te/Ti 1.72 freq 1", scheme, 9, True, 0.19, te=1.72, coll=FULL, freq=1.0)
        analyse("kinetic EM apar+bpar full collisions equal T", scheme, 10, True, 0.19, beta=0.01, bpar=True, coll=FULL)
        analyse("adiabatic full collisions", scheme, 10, False, 0.19, coll=FULL)
