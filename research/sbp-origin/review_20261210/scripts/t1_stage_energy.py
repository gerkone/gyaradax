"""Dense linear stage of one ky block on a small TEST grid: energy form, spectrum, RK4 caps.

Kinetic electrons, circular geometry, no drive (rlt = rln = 0), open chains at ky > 0.
For SBP closures: E = P H (free-energy matrix), sign of E L + (E L)^*, numerical range.
For all closures: eigenvalues, true first RK4 crossing, filtered-probe cap.
Usage: t1_stage_energy.py CODE
"""
import json
import math
import sys
from dataclasses import replace

import numpy as np
import scipy.linalg as sla

code = sys.argv[1]
sys.path[:0] = [code, code + "/scripts/validation"]
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from omegaconf import OmegaConf

from gyaradax import interop
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.interop import config_from_case
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.sbp_parallel import _gyro_field
from gyaradax.solver import filtered_probe as fp
from gyaradax.solver.driver import _ensure_species_arrays


def setup(scheme, shat, beta=0.0, bpar=False, disp=0.0, ns=8, nkx=5, nv=8, nmu=3, me=0.01, krhomax=0.3, eps=0.18,
          rlt=0.0, rln=0.0):
    sp = (interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=rlt, rln=rln),
          interop.Species(mass=me, z=-1.0, temp=1.0, dens=1.0, rlt=rlt, rln=rln))
    case = interop.Case(
        name="c", species=sp, adiabatic=False, te_ad=1.0, ne_ad=1.0, model="circ", q=1.4, shat=shat, eps=eps,
        ns=ns, nvpar=nv, nmu=nmu, vpar_max=3.0, nkx=nkx, nky=2, krhomax=krhomax,
        beta=beta, nlapar=beta > 0, nlbpar=bpar, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=disp, disp_vp=0.0, disp_x=0.0, disp_y=0.0))
    cfg = OmegaConf.create(config_from_case(case))
    opts = dict(backend="jax", mixed_precision=False, fused_linear=False, linear_arith="fp64",
                disable_per_ky_norm=True)
    if scheme != "native":
        opts["parallel_closure"] = scheme
    params = gkparams_from_config(cfg, **opts)
    params = replace(params, n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geom = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geom, stage_coefficients(geom, params)


def first_crossing(lam):
    lam = lam[(lam.real <= 0) & (np.abs(lam) > 1e-10 * np.abs(lam).max())]
    return float(np.min(fp._ray_radius(lam / np.abs(lam)) / np.abs(lam)))


def rk4(M):
    I = np.eye(len(M))
    return I + M @ (I + M @ (I / 2 + M @ (I / 6 + M / 24)))


def analyse(label, scheme, shat, iy, **kw):
    params, geom, pre = setup(scheme, shat, **kw)
    ops = create_ops(pre, "jax", mixed_precision=False)
    shape = tuple(int(x) for x in jnp.broadcast_shapes(pre["fmaxwl"].shape, pre["bessel"].shape))
    blk = shape[:-1]
    n = int(np.prod(blk))

    def embed(vec):
        return jnp.zeros(shape, jnp.complex128).at[..., iy].set(vec.reshape(blk))

    def stage(vec):
        return ops.linear_stage(embed(vec), geom, params, pre)[0][..., iy].ravel()

    def energy_var(vec):
        g = embed(vec)
        phi, apar, bpar = ops.compute_fields(g, geom, params, pre)
        f = g_to_f(g, apar, params, pre) if apar is not None else g
        return (f + pre["sbp"]["maxwell"] * _gyro_field(phi, bpar, pre))[..., iy].ravel()

    eye = jnp.eye(n, dtype=jnp.complex128)
    L = np.asarray(jax.jit(jax.vmap(stage))(eye)).T
    res = dict(case=label, scheme=scheme, shat=shat, iy=iy, n=n,
               ky=float(np.asarray(geom["krho"]).ravel()[iy]),
               open_faces=int((np.asarray(geom["ixplus"])[:, iy] < 0).sum() + (np.asarray(geom["ixminus"])[:, iy] < 0).sum()),
               **kw)
    lam = np.linalg.eigvals(L)
    res["spectral_radius"] = float(np.abs(lam).max())
    res["max_real_eig"] = float(lam.real.max())
    res["max_real_over_radius"] = float(lam.real.max() / np.abs(lam).max())
    k = int(np.argmax(lam.real))
    res["most_unstable_eig"] = [float(lam[k].real), float(lam[k].imag)]
    hx = first_crossing(lam)
    res["true_first_crossing"] = hx
    res["halfdisk_cap"] = 2.6155 / res["spectral_radius"]
    Lj = jnp.asarray(L)
    cap = float(fp.block_stability_limit(lambda v: Lj @ v, (n,), jax.random.key(0), delta=1e-16))
    res["probe_cap"] = cap
    res["probe_cap_over_crossing"] = cap / hx
    res["halfdisk_over_crossing"] = res["halfdisk_cap"] / hx
    if scheme != "native":
        sbp = pre["sbp"]
        P = np.broadcast_to(np.asarray(sbp["mass"] * sbp["norm"]), shape)[..., iy].ravel()
        act = np.broadcast_to(np.asarray(sbp["active"]), shape)[..., iy].ravel()
        H = np.asarray(jax.jit(jax.vmap(energy_var))(eye)).T
        a = np.flatnonzero(act)
        E = (P[:, None] * H)[np.ix_(a, a)]
        La = L[np.ix_(a, a)]
        res["n_active"] = len(a)
        res["E_herm_err"] = float(np.abs(E - E.conj().T).max() / np.abs(E).max())
        E = (E + E.conj().T) / 2
        w, V = np.linalg.eigh(E)
        res["E_min_eig_over_max"] = float(w[0] / w[-1])
        B = E @ La
        Bs = (B + B.conj().T) / 2
        ev = np.linalg.eigvalsh(Bs)
        scale = np.abs(B).max()
        res["energy_rate_max_eig_over_scale"] = float(ev[-1] / scale)
        res["energy_rate_min_eig_over_scale"] = float(ev[0] / scale)
        if w[0] > 0:
            r = (V * np.sqrt(w)) @ V.conj().T
            ri = (V / np.sqrt(w)) @ V.conj().T
            A = r @ La @ ri
            sk = (A - A.conj().T) / 2j
            sy = (A + A.conj().T) / 2
            om = float(np.abs(np.linalg.eigvalsh(sk)).max())
            dmp = np.linalg.eigvalsh(sy)
            nrm = float(np.linalg.norm(A, 2))
            res.update(omega_max=om, damping_max=float(-dmp[0]), growth_max=float(dmp[-1]), energy_norm_L=nrm,
                       radius_over_norm=res["spectral_radius"] / nrm)
            for name, h in (("probe_cap", cap), ("0.95probe", 0.95 * cap), ("crossing", hx)):
                Rm = rk4(h * A)
                s1 = float(np.linalg.norm(Rm, 2))
                pw = max(float(np.linalg.norm(np.linalg.matrix_power(Rm, p), 2)) for p in (2, 4, 8, 16, 32, 64, 128, 256, 512))
                res[f"rk4_norm_at_{name}"] = s1
                res[f"rk4_maxpow_at_{name}"] = pw
            res["cap_norm_2sqrt2"] = 2 * math.sqrt(2) / nrm
            res["cap_norm_over_crossing"] = res["cap_norm_2sqrt2"] / hx
            Rm = rk4(res["cap_norm_2sqrt2"] * A)
            res["rk4_norm_at_normcap"] = float(np.linalg.norm(Rm, 2))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    for shat in (0.8, 3.8):
        for scheme in ("sbp_4_1", "sbp_4_2", "native"):
            for iy in (1, 0):
                analyse("ES", scheme, shat, iy)
                analyse("ES disp_par 1", scheme, shat, iy, disp=1.0)
                analyse("EM apar beta 0.005", scheme, shat, iy, beta=0.005)
                analyse("EM apar+bpar beta 0.005 disp_par 1", scheme, shat, iy, beta=0.005, bpar=True, disp=1.0)
