"""Resolve the native long-wavelength zonal damping source by orbit pitch."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from zonal_reference import gyaradax_setup


def budget(reference, output, nvpar=None, ntheta=None, passing_reference=None):
    geom, params = gyaradax_setup("long", fine=True, nvpar=nvpar, ntheta=ntheta)
    off = replace(params, disp_par=0.)
    native = linear_precompute(geom, params)
    undamped = linear_precompute(geom, off)
    ops = create_ops(native, backend="jax", mixed_precision=False)
    ops0 = create_ops(undamped, backend="jax", mixed_precision=False)
    assert np.all(np.asarray(native["par_stencil_class"]) == 2)
    assert params.idisp == 2

    def rhs(f, operator, p, pre):
        phi = operator.compute_fields(f, geom, p, pre)[0]
        return operator.linear_rhs(f, phi, geom, p, pre)

    def observable(f):
        phi = ops.compute_fields(f, geom, params, native)[0]
        return jnp.sum(geom["ints"] * phi[:, -1, 0])

    vp = geom["vpgr"][:, None, None]
    mu = geom["mugr"][None, :, None]
    b = geom["bn"]
    # Energy above the trapped-passing boundary in units of the mirror well depth.
    eta = (vp**2 + 2*mu*(b-b.max())) / (2*mu*(b.max()-b.min()))
    edges = np.array([-np.inf, -.25, 0., .25, 1., np.inf])
    masks = jnp.stack([(lo <= eta) & (eta < hi) for lo, hi in zip(edges[:-1], edges[1:])])
    masks = masks[..., None, None]
    harmonics = jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]
    f0 = native["fmaxwl"] * native["bessel"] * harmonics
    norm = observable(f0)
    dt = .00625
    scale = native["abs_dum2_par"] / (12*native["sgr_dist"])

    def derivatives(states, source_masks):
        f, tags = states
        d4 = (-jnp.roll(f, 2, 2) + 4*jnp.roll(f, 1, 2) - 6*f
              + 4*jnp.roll(f, -1, 2) - jnp.roll(f, -2, 2))
        # Each tag starts at zero and evolves with the undamped operator.
        free = jax.vmap(lambda g: rhs(g, ops0, off, undamped))(tags)
        return rhs(f, ops, params, native), free + source_masks*(scale*d4)

    def sample(states, sample_index):
        source_masks = masks
        if passing_reference is not None:
            # One sample spans 20 full steps. Both cut times fall on step boundaries.
            period = (sample_index >= 40).astype(int) + (sample_index >= 80).astype(int)
            active = (jnp.arange(3) == period).reshape((3,) + (1,) * f0.ndim)
            source_masks = jnp.concatenate((masks[:2], masks[2:3] * active, masks[3:]))

        def step(_, old):
            def stage(j, y):
                return jax.tree.map(lambda x, dx: x + dt/(4-j)*dx, old, derivatives(y, source_masks))
            return jax.lax.fori_loop(0, 4, stage, old)
        states = jax.lax.fori_loop(0, 20, step, states)
        f, tags = states
        return states, jnp.concatenate((observable(f)[None], jax.vmap(observable)(tags)))/norm

    n_tags = len(edges)-1 + (2 if passing_reference is not None else 0)
    states = f0, jnp.zeros((n_tags, *f0.shape), dtype=f0.dtype)
    advance = jax.jit(lambda y, start: jax.lax.scan(sample, y, start + jnp.arange(80)))
    initial_projection = np.zeros((1, n_tags+1), dtype=complex)
    initial_projection[0, 0] = 1.
    history = [initial_projection]
    for decade in range(10):
        states, trace = advance(states, 80*decade)
        history.append(np.asarray(trace))
        print(f"t = {10*(decade+1)}", flush=True)
    y = np.concatenate(history)
    t = np.arange(len(y))*.125
    suffix = f"-v{nvpar}" if nvpar is not None else ""
    if ntheta is not None:
        suffix += f"-s{ntheta}"
    for model, result in (("native", y[:, 0]), ("off", y[:, 0]-y[:, 1:].sum(axis=1))):
        with np.load(reference / f"{model}-long-True{suffix}.npz") as archived:
            np.testing.assert_array_equal(t, archived["t"])
            np.testing.assert_allclose(result, archived["y"], atol=1e-9, rtol=0)
            print(model, "max closure error", np.max(abs(result-archived["y"])))
    metadata = {}
    if passing_reference is not None:
        with np.load(passing_reference) as archived:
            np.testing.assert_array_equal(t, archived["t"])
            np.testing.assert_array_equal(edges, archived["pitch_edges"])
            combined = np.column_stack((y[:, :3], y[:, 3:6].sum(axis=1), y[:, 6:]))
            np.testing.assert_allclose(combined, archived["y"], atol=1e-10, rtol=0)
            print("max pitch closure error", np.max(abs(combined - archived["y"])))
        metadata["passing_source_edges"] = [0., 5., 10., 100.]
    np.savez(output, t=t, y=y, pitch_edges=edges, **metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nvpar", type=int)
    parser.add_argument("--ntheta", type=int)
    parser.add_argument("--passing-reference", type=Path, help="Split the barely passing source at t=5 and 10 and verify against this unsplit pitch archive.")
    args = parser.parse_args()
    budget(args.reference, args.output, args.nvpar, args.ntheta, args.passing_reference)
