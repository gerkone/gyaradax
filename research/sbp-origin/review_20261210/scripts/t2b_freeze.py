"""The frozen origin, the constrained origin and the rest of the grid, on a small TEST grid.

1) frozen: the linear stage is exactly zero on the kx = ky = 0 plane, also with collisions.
2) constrained against frozen: identical stage output on every other Fourier mode.
3) native closure at the kinetic origin: spectrum of the regularised-field block.
4) RK4 cap of the whole grid with frozen and constrained origin (shared time step).
Usage: t2b_freeze.py CODE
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
from gyaradax.solver.cfl import linear_stability_limit
from gyaradax.solver.driver import _ensure_species_arrays

FULL = dict(collisions=True, coll_freq_override=True, coll_freq=0.05, coll_pitch_angle=True, coll_en_scatter=True,
            coll_friction=True, coll_mom_conservation=True, coll_ene_conservation=True)


def setup(scheme, origin, nkx=3, nky=2, ns=9, nv=16, nmu=6, coll=True, kinetic=True, me=0.04, eps=0.19):
    sp = [interop.Species(mass=1.0, z=1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0)]
    if kinetic:
        sp.append(interop.Species(mass=me, z=-1.0, temp=1.0, dens=1.0, rlt=0.0, rln=0.0))
    kw = dict(nkx=nkx, nky=nky, krhomax=0.3) if nkx > 1 else dict(nkx=1, nky=1, kxmax=0.0, krhomax=0.0)
    case = interop.Case(
        name="c", species=tuple(sp), adiabatic=not kinetic, te_ad=1.0, ne_ad=1.0, model="circ", q=1.4, shat=0.8,
        eps=eps, ns=ns, nvpar=nv, nmu=nmu, vpar_max=3.0, beta=0.0, nlapar=False, dt=1e-3, naverage=10**8,
        dissipation=dict(disp_par=0.0, disp_vp=0.0, disp_x=0.0, disp_y=0.0), **kw)
    config = config_from_case(case)
    if nkx == 1:
        config["geometry"].update(Rref=1.0, kxmax=0.0, kymax=0.0)
    cfg = OmegaConf.create(config)
    opts = dict(backend="jax", mixed_precision=False, fused_linear=False, linear_arith="fp64", disable_per_ky_norm=True)
    if scheme != "native":
        opts.update(parallel_closure=scheme, sbp_origin=origin)
    if coll:
        opts.update(FULL)
    params = replace(gkparams_from_config(cfg, **opts), n_gpus_sp=1, n_gpus_vp=1, n_gpus_mu=1)
    geom = _ensure_species_arrays(compute_geometry_from_config(cfg), params)
    return params, geom, stage_coefficients(geom, params)


out = {}
rng = np.random.default_rng(0)
for scheme in ("sbp_4_1", "sbp_4_2"):
    res = {}
    stages = {}
    for origin in ("frozen", "constrained"):
        params, geom, pre = setup(scheme, origin)
        shape = tuple(int(x) for x in jnp.broadcast_shapes(pre["fmaxwl"].shape, pre["bessel"].shape))
        if origin == "frozen":
            g = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            g = g * np.asarray(pre["fmaxwl"])
            kx, ky = np.asarray(geom["kxrh"]).ravel(), np.asarray(geom["krho"]).ravel()
            ix, iy = int(np.argmin(np.abs(kx))), int(np.argmin(np.abs(ky)))
            res["kx"], res["ky"] = kx.tolist(), ky.tolist()
        ops = create_ops(pre, "jax", mixed_precision=False)
        stages[origin] = np.asarray(ops.linear_stage(jnp.asarray(g), geom, params, pre)[0])
        res[origin + "_cap"] = float(linear_stability_limit(geom, params, pre))
    pn, gn, pren = setup("native", None)
    native = np.asarray(create_ops(pren, "jax", mixed_precision=False).linear_stage(jnp.asarray(g), gn, pn, pren)[0])
    res["frozen_origin_max_abs"] = float(np.abs(stages["frozen"][..., ix, iy]).max())
    res["native_origin_max_abs"] = float(np.abs(native[..., ix, iy]).max())
    res["constrained_origin_max_abs"] = float(np.abs(stages["constrained"][..., ix, iy]).max())
    mask = np.ones(shape[-2:], bool)
    mask[ix, iy] = False
    res["other_modes_bitwise_equal"] = bool(np.array_equal(stages["frozen"][..., mask], stages["constrained"][..., mask]))
    res["other_modes_max_abs_diff"] = float(np.abs(stages["frozen"][..., mask] - stages["constrained"][..., mask]).max())
    out[scheme] = res

# native closure on the isolated kinetic origin
for coll in (False, True):
    params, geom, pre = setup("native", None, nkx=1, nky=1, nv=12, nmu=4, coll=coll)
    ops = create_ops(pre, "jax", mixed_precision=False)
    shape = tuple(int(x) for x in jnp.broadcast_shapes(pre["fmaxwl"].shape, pre["bessel"].shape))
    n = int(np.prod(shape))
    L = np.asarray(jax.jit(jax.vmap(lambda v: ops.linear_stage(v.reshape(shape), geom, params, pre)[0].ravel()))(
        jnp.eye(n, dtype=jnp.complex128))).T
    lam = np.linalg.eigvals(L)
    k = int(np.argmax(lam.real))
    out["native_kinetic_origin" + ("_coll" if coll else "")] = dict(
        n=n, max_real=float(lam.real.max()), at=[float(lam[k].real), float(lam[k].imag)],
        spectral_radius=float(np.abs(lam).max()), n_growing=int((lam.real > 1e-8 * np.abs(lam).max()).sum()))
print(json.dumps(out, indent=1))
