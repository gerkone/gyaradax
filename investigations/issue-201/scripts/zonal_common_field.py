"""Generate and replay the RK4 stage fields of the undamped long zonal benchmark."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from zonal_reference import gyaradax_setup


def setup(ns, nv):
    geom, params = gyaradax_setup("long", fine=True, ntheta=ns, nvpar=nv, strength=0.)
    pre = linear_precompute(geom, params)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    initial = pre["fmaxwl"] * pre["bessel"] * jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]

    def field(f):
        return ops.compute_fields(f, geom, params, pre)[0]

    def rhs(f, phi):
        return ops.linear_rhs(f, phi, geom, params, pre)

    return geom, initial, field, rhs


def first_alias_weight(vp):
    """First folded cosine including the cubic midpoint transfer at 160 nodes."""
    phase = 2*np.pi*160*(vp + 4.)/8.
    omega = 2*np.pi*160/len(vp)
    transfer = (9*np.cos(omega/2) - np.cos(3*omega/2))/8
    return (-2*transfer*jnp.cos(phase))[:, None, None, None, None]


def cubic_restriction(fine_velocity, coarse_velocity):
    nodes_fine = np.asarray(fine_velocity)
    target = np.asarray(coarse_velocity)
    # The velocity grids are cell centered. Use four fine nodes per coarse
    # midpoint and one-sided cubic interpolation in the boundary cells.
    idx = np.clip(np.searchsorted(nodes_fine, target)-2, 0, len(nodes_fine)-4)
    indices = idx[:, None]+np.arange(4)
    nodes = nodes_fine[indices]
    weights = np.ones_like(nodes)
    for i in range(4):
        for j in range(4):
            if i != j:
                weights[:, i] *= (target-nodes[:, j])/(nodes[:, i]-nodes[:, j])

    def restrict(f):
        return sum(w[:, None, None, None, None]*f[ix] for ix, w in zip(indices.T, weights.T))

    return restrict


def run(folder, ns, nv, mode):
    folder.mkdir(parents=True, exist_ok=True)
    geom, initial, field, rhs = setup(ns, nv)
    coarse, _, coarse_field, _ = setup(ns, 160) if nv != 160 else (geom, initial, field, rhs)
    edges = np.array([-np.inf, -.25, 0., .25, 1., np.inf])
    vp = coarse["vpgr"][:, None, None]
    b = coarse["bn"]
    mu = coarse["mugr"][None, :, None]
    eta = (vp**2/(2*mu) + b-b.max())/(b.max()-b.min())
    masks = jnp.stack([(lo <= eta) & (eta < hi) for lo, hi in zip(edges[:-1], edges[1:])])

    def mean(phi):
        return jnp.sum(coarse["ints"] * phi[:, -1, 0])

    restrict = cubic_restriction(geom["vpgr"], coarse["vpgr"]) if nv != 160 else None

    # At every coarse cell center the first folded cosine equals -1.
    # Its +m and -m Fourier coefficients therefore contribute -2 <f cos>.
    # Apply the midpoint cubic transfer factor before comparing with the
    # directly sampled field. Edge extrapolation is included only in the latter.
    if nv >= 640:
        alias_weight = first_alias_weight(geom["vpgr"])
        fine_eta = ((geom["vpgr"][:, None, None]**2/(2*mu) + b-b.max())/(b.max()-b.min()))
        far_passing = (fine_eta >= 1.)[..., None, None]

    def diagnose(f):
        sampled = restrict(f) if restrict is not None else f
        pitch = jax.vmap(lambda mask: mean(coarse_field(mask[..., None, None]*sampled)))(masks)
        values = jnp.concatenate((mean(field(f))[None], mean(coarse_field(sampled))[None], pitch))
        if nv >= 640:
            folded = alias_weight*f
            values = jnp.concatenate((values, jnp.stack((mean(field(folded)),
                                                         mean(field(folded*far_passing))))))
        return values

    # Chunk the stage-field history by ten time units to bound device memory.
    def sample(f, block):
        def step(old, prescribed):
            def stage(y, j):
                phi = field(y) if mode == "drive" else prescribed[j]
                return old + (.00625/(4-j))*rhs(y, phi), phi if mode == "drive" else None
            return jax.lax.scan(stage, old, jnp.arange(4))
        f, stages = jax.lax.scan(step, f, block, length=20)
        return f, (diagnose(f), stages)

    advance = jax.jit(lambda f, history: jax.lax.scan(sample, f, history, length=80))
    f = initial
    trace = [np.asarray(diagnose(f))[None]]
    for chunk in range(10):
        path = folder / f"s{ns}-stage-{chunk}.npy"
        history = None if mode == "drive" else np.load(path)
        f, (values, stages) = advance(f, history)
        trace.append(np.asarray(values))
        if mode == "drive":
            np.save(path, np.asarray(stages))
        print(f"{mode} {ns}x{nv} t={10*(chunk+1)}", flush=True)
    values = np.concatenate(trace)
    np.testing.assert_allclose(values[:, 2:7].sum(axis=1), values[:, 1], atol=2e-8, rtol=2e-12)
    np.savez(folder/f"s{ns}-v{nv}-{mode}.npz", t=np.arange(801)/8, values=values[:, :7], edges=edges,
             first_alias=values[:, 7:8], far_passing_alias=values[:, 8:9])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("ntheta", type=int, choices=[48, 96])
    parser.add_argument("nvpar", type=int, choices=[160, 320, 640, 1280])
    parser.add_argument("mode", choices=["drive", "replay"])
    args = parser.parse_args()
    if args.mode == "drive" and args.nvpar != 320:
        parser.error("generate the common field at 320 velocities")
    run(args.folder, args.ntheta, args.nvpar, args.mode)
