"""Field-free parallel orbit at kx = ky = 0 against the analytic streaming + mirror rate.

Compares native terms I + IV, the production SBP orbit (sbp_parallel_rhs, the operator used at k != 0)
and the constrained-origin orbit. Circular geometry q 1.4, shat 0.8, eps 0.19, one ion species.
Reference: spectral d/ds of B, analytic d/dv. All grids are TEST grids. Usage: t3_orbit_consistency.py CODE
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
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.interop import config_from_case
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.sbp_origin import _orbit
from gyaradax.operators.sbp_parallel import sbp_parallel_rhs
from gyaradax.solver.driver import _ensure_species_arrays


def setup(scheme, ns, nvpar, nmu, eps=0.19, vmax=3.0):
    case = interop.Case(
        name="c", species=(interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0),),
        adiabatic=True, te_ad=1.0, ne_ad=1.0, model="circ", q=1.4, shat=0.8, eps=eps,
        ns=ns, nvpar=nvpar, nmu=nmu, vpar_max=vmax, nkx=1, nky=1, kxmax=0.0, krhomax=0.0,
        beta=0.0, nlapar=False, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0))
    config = config_from_case(case)
    config["geometry"].update(Rref=1.0, kxmax=0.0, kymax=0.0)
    cfg = OmegaConf.create(config)
    opts = dict(backend="jax", mixed_precision=False, fused_linear=False, linear_arith="fp64", disable_per_ky_norm=True)
    if scheme != "native":
        opts.update(parallel_closure=scheme, sbp_origin="constrained")
    params = replace(gkparams_from_config(cfg, **opts), n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geom = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geom, stage_coefficients(geom, params)


def sdiff(y):
    n = y.shape[-1]
    k = 2j * np.pi * np.fft.fftfreq(n, d=1.0 / n)
    return np.fft.ifft(k * np.fft.fft(y, axis=-1), axis=-1).real


def run(ns, nvpar, nmu, vmax=3.0, eps=0.19):
    out = {}
    for scheme in ("native", "sbp_4_1", "sbp_4_2"):
        params, geom, pre = setup(scheme, ns, nvpar, nmu, eps, vmax)
        s, v, mu, bn = (np.asarray(geom[k]).ravel() for k in ("sgrid", "vpgr", "mugr", "bn"))
        V, MU, S, B = v[:, None, None], mu[None, :, None], s[None, None, :], bn[None, None, :]
        full = (len(v), len(mu), ns, 1, 1)
        fm, upar, utrap = (np.broadcast_to(np.asarray(pre[k]), full)[..., 0, 0] for k in ("fmaxwl", "upar", "utrap"))
        dB = sdiff(bn)[None, None, :]
        one = np.ones_like(fm)
        poly = 1 + 0.5 * V + 0.3 * V**2
        en = V**2 + 2 * MU * B
        states = {
            "maxwellian": (one, 0 * one, 0 * one),
            "energy": (en * one, 2 * MU * dB * one, 2 * V * one),
            "v_only": ((V + 0.5 * V**2) * one, 0 * one, (1 + V) * one),
            "smooth": (np.cos(2 * np.pi * S) * poly + 0.2 * np.sin(4 * np.pi * S) * MU,
                       -2 * np.pi * np.sin(2 * np.pi * S) * poly + 0.8 * np.pi * np.cos(4 * np.pi * S) * MU,
                       np.cos(2 * np.pi * S) * (0.5 + 0.6 * V) * one),
        }
        w = (np.asarray(geom["intvp"]).ravel()[:, None, None] * np.asarray(geom["intmu"]).ravel()[None, :, None]
             * B / np.abs(np.asarray(geom["ffun"]).ravel())[None, None, :])
        inner = (np.abs(V) <= 2.0) & (MU <= 2.0) & np.ones_like(fm, bool)

        def nrm(z, sel):
            return float(np.sqrt((w * np.where(np.isnan(z), 0, z) ** 2 / fm)[sel].sum()))

        scale = nrm(upar * fm * (-2 * np.pi * np.sin(2 * np.pi * S) * poly), slice(None))
        for name, (x, dxs, dxv) in states.items():
            f = fm * x
            exact = upar * fm * (dxs - 2 * MU * dB * x) + utrap * fm * (dxv - 2 * V * x)
            df = jnp.asarray(f[..., None, None].astype(complex))
            phi = jnp.zeros((ns, 1, 1), complex)
            if scheme == "native":
                ops = create_ops(pre, "jax", mixed_precision=False)
                rates = {"native": np.asarray(ops.linear_rhs(df, phi, geom, params, pre))[..., 0, 0].real}
                out[f"{name}:exact_norm"] = nrm(exact, slice(None)) / scale
            else:
                prod = np.asarray(sbp_parallel_rhs(df, phi, None, None, params, pre))[..., 0, 0].real
                o = pre["sbp"]["origin"]
                mass = np.asarray(o["mass"])
                orb = np.asarray(_orbit(jnp.asarray(x * (mass > 0)), o))
                origin = np.where(mass > 0, fm * orb / np.where(mass > 0, mass, 1), np.nan)
                rates = {scheme + "_production": prod, scheme + "_origin": origin}
                out.setdefault("active_fraction", {})[scheme] = float((mass > 0).mean())
            for key, r in rates.items():
                err = np.where(np.isnan(r), 0, r - exact)
                out[f"{name}:{key}:all"] = nrm(err, slice(None)) / scale
                out[f"{name}:{key}:inner"] = nrm(err, inner) / scale
    return out


if __name__ == "__main__":
    grids = ((16, 32, 12, 3.0), (32, 32, 12, 3.0), (64, 32, 12, 3.0), (128, 32, 12, 3.0),
             (128, 64, 24, 3.0), (128, 128, 48, 3.0), (128, 64, 24, 4.0), (128, 128, 48, 4.0))
    for ns, nvpar, nmu, vmax in grids:
        print(json.dumps(dict(ns=ns, nvpar=nvpar, nmu=nmu, vmax=vmax, **run(ns, nvpar, nmu, vmax))), flush=True)
