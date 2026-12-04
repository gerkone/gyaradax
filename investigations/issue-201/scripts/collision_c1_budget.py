"""Replay the PR 43 C1 launch with checkpoints and a term-resolved work budget.

Put the pinned PR 43 scripts/validation directory on PYTHONPATH with the repo root.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import collisions as deck

from collision_packed import packed_coefficients
from gyaradax.backends._jax import JAXOps
from gyaradax.operators import precompute
from gyaradax.operators.collisions import collision_rhs
from gyaradax.operators.poisson import calculate_phi
from gyaradax.solver import driver

NU = .002


def launch(fm, geom, kind):
    rng = np.random.default_rng(201)
    if kind == "archive":
        noise = rng.normal(size=fm.shape) + 1j*rng.normal(size=fm.shape)
    else:
        # Fixed, resolved function of the physical coordinates, shared by both meshes.
        x = np.asarray(geom["vpgr"])[:, None, None]
        r = np.sqrt(2*np.asarray(geom["mugr"])[None, :, None]*np.asarray(geom["bn"]))
        s = 2*np.pi*np.asarray(geom["sgrid"])
        noise = np.zeros(fm.shape, complex)
        for k in range(1, 13):
            a, b = rng.uniform(-3, 3, 2)
            noise += (rng.normal()+1j*rng.normal())*np.exp(1j*(a*x+k%5*s))*np.cos(b*r)
        noise /= np.sqrt(12)
    return 1e-4 * fm * noise


def diagnostics(g, p, pre):
    ops = JAXOps(pre, mixed_precision=p.mixed_precision)
    nodamp = precompute.linear_precompute(g, replace(p, disp_par=0., collisions=False))
    metric = (g['intvp'][:, None, None] * g['intmu'][None, :, None]
              / abs(g['ffun']) / pre['fmaxwl'][:, :, :, 0, 0])
    def measure(f):
        phi = calculate_phi(g, f, params=p, pre=pre)
        terms = ops._linear_rhs_terms(f, phi, p, pre)
        undamped = ops._linear_rhs_terms(f, phi, replace(p, collisions=False, disp_par=0.), nodamp)
        bare = collision_rhs(f, pre['coll_stencil'])
        par = 'I_par_streaming_plus_diss'
        groups = dict(bare=bare, xu=terms['collisions']-bare,
                      orbit=undamped[par]+terms['IV_trapping']+terms['II_drift_df'],
                      damping=terms[par]-undamped[par]+terms['disp_par_conserve'],
                      electric=terms['VII_landau_phi']+terms['VIII_curv_phi'])
        mode = f[:, :, :, -1, 0]
        field_column = (pre['fmaxwl']*pre['bessel']*phi)[:, :, :, -1, 0]
        def inner(a,b):
            return jnp.sum(metric*jnp.real(a.conj()*b))
        norm2 = inner(mode,mode)
        energy2 = norm2 + inner(field_column,mode)
        result = dict(norm=jnp.sqrt(norm2), energy2=energy2,
                      phi=jnp.sum(phi[:,-1,0]*g['ints'])/jnp.sum(g['ints']))
        total = ops.linear_rhs(f,phi,g,p,pre)
        groups['total'] = total
        for key, rhs in groups.items():
            rhs = rhs[:, :, :, -1, 0]
            result['kin_'+key] = inner(mode,rhs)/(NU*norm2)
            result['field_'+key] = inner(field_column,rhs)/(NU*norm2)
        return result
    return jax.jit(measure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stencil", choices=["native","repaired"])
    parser.add_argument("--grid", choices=deck.C1_GRIDS, default="base")
    parser.add_argument("--launch", choices=["archive","resolved"], default="archive")
    parser.add_argument("--restart14", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"c1-{args.stencil}-{args.grid}-{args.launch}"
    start = 14 if args.restart14 else 0
    dt = .005 if args.restart14 else .01
    stride = 10.
    advance = driver.gk_run
    measure = None
    step = 0
    def sampled(f,g,p,state,steps,pre):
        nonlocal measure, step
        if measure is None:
            measure = diagnostics(g,p,pre)
            if args.restart14:
                f = jnp.asarray(np.load(args.out/f"{tag}-14.npy"))
            else:
                z = launch(pre['fmaxwl'][:,:,:,0,0],g,args.launch)
                f = jnp.zeros_like(f).at[:,:,:,2,0].set(z).at[:,:,:,0,0].set(z.conj())
                np.save(args.out/f"{tag}-0.npy", f)
        result = advance(f,g,p,state,steps,pre)
        step += 1
        updated = result[0]
        t = start/NU + step*stride
        values = {k:np.asarray(v).item() for k,v in measure(updated).items()}
        phi = values.pop("phi")
        row = dict(t=t,dt=p.dt,phi_real=phi.real,phi_imag=phi.imag,**values)
        if not np.all(np.isfinite(list(row.values()))):
            raise FloatingPointError(f"Nonfinite state at {t}")
        writer = csv.DictWriter(handle, fieldnames=row)
        if step == 1:
            writer.writeheader()
        writer.writerow(row)
        if step%25 == 0:
            handle.flush()
        if round(t*NU,8) in (4.,6.,12.,14.,15.,16.):
            suffix = "-half" if args.restart14 else ""
            np.save(args.out/f"{tag}-{t*NU:.0f}{suffix}.npy",updated)
        return result
    coeff = packed_coefficients if args.stencil == "repaired" else precompute.precompute_collisions
    suffix = "-half" if args.restart14 else ""
    with (args.out/f"{tag}{suffix}.csv").open("x") as handle, patch.object(
        precompute,"precompute_collisions",coeff
    ), patch.object(driver,"gk_run",sampled):
        deck.zg.zonal_run(1.4,.1,[.01],deck.C1_GRIDS[args.grid],(16-start)/NU,
                          dt_sample=stride,dt_max=dt,coll=dict(coll_freq=NU,**deck.C1_OPS["c1"]))


if __name__ == "__main__":
    main()
