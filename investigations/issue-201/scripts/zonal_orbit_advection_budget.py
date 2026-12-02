"""Resolve the undamped orbit-advection stencil controls into additive field responses."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from zonal_reference import gyaradax_setup, mirror_difference, parallel_difference


def budget(folder, control):
    ns = 96 if control == "stream" else 48
    geom, p = gyaradax_setup("long", fine=True, ntheta=ns, nvpar=320, strength=0.)
    pre = linear_precompute(geom, p)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    assert np.all(np.asarray(pre["par_stencil_class"]) == 2)

    def field(f):
        return ops.compute_fields(f, geom, p, pre)[0]

    def project(f):
        return jnp.sum(geom["ints"]*field(f)[:, -1, 0])

    vp = geom["vpgr"][:, None, None]
    mu = geom["mugr"][None, :, None]
    b = geom["bn"]
    eta = (vp**2 + 2*mu*(b-b.max()))/(2*mu*(b.max()-b.min()))
    near = (jnp.abs(eta) < .25)[..., None, None]
    spacing = pre["sgr_dist"]
    def rhs(state):
        f, tags = state
        phi = field(f)
        if control == "stream":
            advection = pre["upar"]*parallel_difference(f, spacing)
            electric = pre["term7_fac"]*parallel_difference(pre["bessel"]*phi, spacing)
            sources = jnp.stack((near*advection, (~near)*advection, electric))
            defect = advection + electric
        else:
            defect = pre["utrap"]*mirror_difference(f, pre["dvp"], 2)
            sources = jnp.stack((near*defect, (~near)*defect))
        base = ops.linear_rhs(f, phi, geom, p, pre)
        tag_rhs = jax.vmap(lambda g: ops.linear_rhs(g, field(g), geom, p, pre))(tags)
        return base+defect, tag_rhs+sources

    f0 = pre["fmaxwl"]*pre["bessel"]*jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]
    norm = project(f0)
    def sample(state, _):
        def step(_, old):
            def stage(j, y):
                return jax.tree.map(lambda x, dx: x + .00625/(4-j)*dx, old, rhs(y))
            return jax.lax.fori_loop(0, 4, stage, old)
        state = jax.lax.fori_loop(0, 20, step, state)
        return state, jnp.concatenate((project(state[0])[None], jax.vmap(project)(state[1])))/norm

    nsrc = 3 if control == "stream" else 2
    state = f0, jnp.zeros((nsrc, *f0.shape), dtype=f0.dtype)
    advance = jax.jit(lambda y: jax.lax.scan(sample, y, None, length=80))
    history = [np.array([[1.] + [0.]*nsrc])]
    for _ in range(10):
        state, trace = advance(state)
        history.append(np.asarray(trace))
    y = np.concatenate(history)
    prefix = f"off-long-True-v320-s{ns}"
    coarse_run = "coarse-both" if control == "stream" else "mirror2"
    fine = np.load(folder/f"{prefix}-t200.npz")["y"][:801]
    coarse = np.load(folder/f"{prefix}-{coarse_run}.npz")["y"]
    print("max closure", np.max(abs(y[:, 1:].sum(axis=1)-(coarse-fine))))
    np.testing.assert_allclose(y[:, 0], coarse, atol=1e-10, rtol=0)
    np.testing.assert_allclose(y[:, 1:].sum(axis=1), coarse-fine, atol=1e-10, rtol=0)
    np.savez(folder/f"{control}-source.npz", t=np.arange(801)*.125, y=y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("control", choices=["stream", "mirror"])
    args = parser.parse_args()
    budget(args.folder, args.control)
