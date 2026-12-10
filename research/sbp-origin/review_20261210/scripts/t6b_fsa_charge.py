"""Flux-surface-averaged charge rate of the field-free parallel orbit (streaming + mirror) at k = 0.

In the continuum the rate is zero for every distribution. Compares native terms I + IV, the production
SBP orbit (sbp_parallel_rhs, used at every k != 0) and the constrained-origin orbit. Circular geometry
q 1.4, shat 0.8, eps 0.19, one ion species, TEST grids. Usage: t6b_fsa_charge.py CODE
"""
import json
import sys

import numpy as np

code = sys.argv[1]
sys.path[:0] = [code, code + "/scripts/validation", __file__.rsplit("/", 1)[0]]
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gyaradax.backends import create_ops
from gyaradax.operators.sbp_origin import _orbit
from gyaradax.operators.sbp_parallel import block_weights, sbp_parallel_rhs
from t3_orbit_consistency import setup

rng = np.random.default_rng(0)
for ns in (16, 18, 32, 64):
    row = dict(ns=ns, nvpar=32, nmu=12)
    for scheme in ("native", "sbp_4_1", "sbp_4_2"):
        params, geom, pre = setup(scheme, ns, 32, 12)
        s, v, mu, bn, ffun = (np.asarray(geom[k]).ravel() for k in ("sgrid", "vpgr", "mugr", "bn", "ffun"))
        V, MU, S = v[:, None, None], mu[None, :, None], s[None, None, :]
        full = (len(v), len(mu), ns, 1, 1)
        fm = np.broadcast_to(np.asarray(pre["fmaxwl"]), full)[..., 0, 0]
        wv = np.asarray(geom["intvp"]).ravel()[:, None, None] * np.asarray(geom["intmu"]).ravel()[None, :, None]
        ds = float(geom["sgr_dist"])
        norm = ds * (np.ones(ns) if scheme == "native" else block_weights(scheme, ns))
        c = wv * (norm / np.abs(ffun))[None, None, :]
        states = {
            "maxwellian": fm.copy(),
            "smooth": fm * (np.cos(2 * np.pi * S) * (1 + 0.5 * V + 0.3 * V**2) + 0.2 * np.sin(4 * np.pi * S) * MU + 1),
            "random": fm * rng.normal(size=fm.shape),
        }
        phi = jnp.zeros((ns, 1, 1), complex)
        for name, f in states.items():
            df = jnp.asarray(f[..., None, None].astype(complex))
            if scheme == "native":
                rates = {"native": np.asarray(create_ops(pre, "jax", mixed_precision=False).linear_rhs(df, phi, geom, params, pre))[..., 0, 0].real}
            else:
                o = pre["sbp"]["origin"]
                mass = np.asarray(o["mass"])
                orb = np.asarray(_orbit(jnp.asarray(np.where(mass > 0, f / fm, 0)), o))
                rates = {scheme + "_production": np.asarray(sbp_parallel_rhs(df, phi, None, None, params, pre))[..., 0, 0].real,
                         scheme + "_origin": np.where(mass > 0, fm * orb / np.where(mass > 0, mass, 1), 0)}
            for key, r in rates.items():
                cc = c * (np.asarray(pre["sbp"]["origin"]["theta"]) if key.endswith("origin") else 1)
                row[f"{name}:{key}"] = float(np.sum(cc * r) / np.sum(np.abs(cc * r)))
                # same total, in units of (total charge of the state) per unit time
                row[f"{name}:{key}:per_time"] = float(np.sum(cc * r) / np.sum(np.abs(cc * f)))
    print(json.dumps(row), flush=True)
