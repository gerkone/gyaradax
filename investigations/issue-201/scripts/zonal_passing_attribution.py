"""Measure the late coarse-grid field response to stage-resolved barely passing sources."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute
from score_passing_transient import stencil_taps
from zonal_reference import gyaradax_setup


DT = .00625
CHUNK = 20  # One archived output interval
WEIGHTS = (-1, 4, -6, 4, -1)


def model(ns, nv, strength):
    g, p = gyaradax_setup("long", True, nv, ns, strength)
    pre = linear_precompute(g, p)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    assert p.idisp == 2 and np.all(np.asarray(pre["par_stencil_class"]) == 2)

    def field(f):
        return ops.compute_fields(f, g, p, pre)[0]

    def rhs(f):
        return ops.linear_rhs(f, field(f), g, p, pre)

    f0 = pre["fmaxwl"] * pre["bessel"] * jnp.array([1., 0., 1.], dtype=jnp.complex128)[None, :, None]
    norm = jnp.dot(g["ints"], field(f0)[:, -1, 0])

    def observable(f):
        return jnp.dot(g["ints"], field(f)[:, -1, 0])/norm

    geometry = {key: np.asarray(g[name]) for key, name in
                [('s','sgrid'), ('v','vpgr'), ('b','bn'), ('mu','mugr')]}
    return rhs, f0, observable, geometry, pre["abs_dum2_par"]/(12*pre["sgr_dist"])


def run(ns, nv, start, end, folder, archive, periods):
    native, initial, measure, coarse, scale = model(48, 160, 1.)
    off = model(48, 160, 0.)[0]
    fine, f, fine_measure, geometry, _ = model(ns, nv, 0.)
    eta = ((coarse["v"][:, None, None]**2/(2*coarse["mu"][None, :, None])
            + coarse["b"]-coarse["b"].max()) / np.ptp(coarse["b"]))
    rows = np.where((eta >= 0) & (eta < .25))
    iv, im, js = map(jnp.asarray, rows)
    # Only the positive radial Fourier mode enters the measured zonal field.
    # Radial modes evolve independently in this linear axisymmetric deck.
    taps = stencil_taps(coarse, geometry, rows, 3)
    index, weights = [], []
    for c, (vi, si, w) in zip(WEIGHTS, taps):
        index.append(((vi*len(coarse["mu"])+rows[1][:, None, None])*ns+si).reshape(len(iv), -1))
        weights.append(c*w.reshape(len(iv), -1))
    index = jnp.asarray(np.concatenate(index, axis=1))
    weights = jnp.asarray(np.concatenate(weights, axis=1))

    @jax.jit
    def advance_fine(old):
        def step(old, _):
            def stage(y, j):
                values = y[:, :, :, -1, 0].reshape(-1)[index]
                return old + DT/(4-j)*fine(y), jnp.sum(values*weights, axis=1)
            return jax.lax.scan(stage, old, jnp.arange(4))
        return jax.lax.scan(step, old, None, length=CHUNK)

    @jax.jit
    def fine_prefix(f, steps):
        def step(_, old):
            return jax.lax.fori_loop(0, 4, lambda j, y: old+DT/(4-j)*fine(y), old)
        return jax.lax.fori_loop(0, steps, step, f)

    def coarse_d4(f):
        return sum(c*f[iv, im, (js+d)%48, -1, 0] for d, c in zip(range(-2, 3), WEIGHTS))

    row_scale = jnp.broadcast_to(scale, initial.shape)[iv, im, js, -1, 0]

    @jax.jit
    def advance_coarse(state, fine_d4, active, complement):
        def step(old, inputs):
            def stage(y, inputs):
                j, fine_source = inputs
                n, u, tags = y
                dn, du = coarse_d4(n), coarse_d4(u)
                # First three terms resolve the interval. The fourth directly
                # measures its native source, the fifth the rest after t=10.
                sources = jnp.stack((active*fine_source, active*(du-fine_source),
                                     active*(dn-du), active*dn, complement*dn))*row_scale
                driven = jax.vmap(off)(tags).at[:, iv, im, js, -1, 0].add(sources)
                deriv = native(n), off(u), driven
                return jax.tree.map(lambda x, dx: x+DT/(4-j)*dx, old, deriv), None
            return jax.lax.scan(stage, old, (jnp.arange(4), inputs))[0], None
        return jax.lax.scan(step, state, fine_d4)[0]

    with np.load(archive) as a:
        assert float(a["dt"]) == DT
        ref = a["y"]
    with np.load(periods) as a:
        expected = a["y"][:, 5]
        archived_native = a["y"][:, 0]
        np.testing.assert_array_equal(a['t'], np.arange(801)/8)
    f = fine_prefix(f, round(start/DT))
    fine_obs = jax.jit(fine_measure)
    fine_error = abs(complex(fine_obs(f))-ref[8*start])
    state = initial, initial, jnp.zeros((5, *initial.shape), initial.dtype)
    history = [np.array([1., 0., 0., 0., 0., 0.])]
    empty = jnp.zeros((CHUNK, 4, len(iv)), dtype=initial.dtype)
    observe = jax.jit(lambda y: jnp.concatenate((measure(y[0])[None], jax.vmap(measure)(y[2]))))
    for k in range(800):
        active = 8*start <= k < 8*end
        data = empty
        if active:
            f, data = advance_fine(f)
            fine_error = max(fine_error, abs(complex(fine_obs(f))-ref[k+1]))
        state = advance_coarse(state, data, active, k >= 80 and not active)
        history.append(np.asarray(observe(state)))
        if (k+1)%80 == 0:
            print("t =", (k+1)/8, flush=True)
    y = np.asarray(history)
    for result, target in [(y[:, 0], archived_native), (y[:, 1:4].sum(axis=1), y[:, 4]),
                           (y[:, 4]+y[:, 5], expected)]:
        np.testing.assert_allclose(result, target, atol=1e-10, rtol=0)
        print("max field closure error", np.max(abs(result-target)))
    assert fine_error < 1e-9, fine_error
    print("max fine field discrepancy", fine_error)
    print("window means", np.trapezoid(y[640:].real, dx=.125, axis=0)/20)
    np.savez(folder, t=np.arange(801)/8, y=y, fine_error=fine_error,
             columns=['native','reference','distortion','feedback','direct','complement'])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ns', 'nv', 'start', 'end'):
        p.add_argument(name, type=int)
    for name in ('output', 'fine_archive', 'period_archive'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if not 10 <= a.start < a.end <= 100:
        p.error("source times must satisfy 10 <= start < end <= 100")
    run(a.ns, a.nv, a.start, a.end, a.output, a.fine_archive, a.period_archive)
