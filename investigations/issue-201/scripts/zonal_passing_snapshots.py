"""Save the positive-k radial mode during the long-wavelength zonal transient."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from zonal_reference import gyaradax_setup


def run(folder, archive, ns, nv, native, end):
    folder.mkdir(exist_ok=True, parents=True)
    geom, params = gyaradax_setup("long", True, nv, ns, float(native))
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    initial = pre["fmaxwl"] * pre["bessel"] * jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]
    with np.load(archive) as ref:
        dt, times, trace = float(ref["dt"]), ref["t"], ref["y"]

    def phi(f):
        return ops.compute_fields(f, geom, params, pre)[0]

    def mean(f):
        return jnp.sum(geom["ints"] * phi(f)[:, -1, 0])

    @jax.jit
    def advance(f, steps):
        def step(_, old):
            def stage(j, y):
                rhs = ops.linear_rhs(y, phi(y), geom, params, pre)
                return old + dt/(4-j)*rhs
            return jax.lax.fori_loop(0, 4, stage, old)
        return jax.lax.fori_loop(0, steps, step, f)

    f, previous = initial, 0
    norm = mean(initial)
    v = np.asarray(geom["vpgr"])
    # All barely passing coarse rows, their angular stencil, and buffer for interpolation.
    cut = np.flatnonzero(abs(v) < 2.25)
    np.savez(folder/"geometry.npz", v=v[cut], mu=geom["mugr"], s=geom["sgrid"], b=geom["bn"],
             intmu=geom["intmu"], ints=geom["ints"], intvp=geom["intvp"][cut],
             fm=pre["fmaxwl"][cut, :, :, 0, 0])
    for t in (0, 2, 5, 10, 20, 40, 60, 80):
        if t > end:
            break
        if t:
            f = advance(f, round((t-previous)/dt))
        value = complex(mean(f)/norm)
        recorded = trace[np.flatnonzero(times == t).item()]
        np.testing.assert_allclose(value, recorded, atol=1e-9, rtol=0)
        np.save(folder/f"f{t}.npy", np.asarray(f[cut, :, :, -1, 0]))
        print(t, abs(value-recorded), flush=True)
        previous = t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("ns", type=int)
    p.add_argument("nv", type=int)
    p.add_argument("--native", action="store_true")
    p.add_argument("--end", type=int, choices=(2, 5, 10, 20, 40, 60, 80), default=80)
    args = p.parse_args()
    run(args.folder, args.archive, args.ns, args.nv, args.native, args.end)
