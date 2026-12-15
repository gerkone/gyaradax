"""Confirm C6 through the full production RK4 step, including origin projection."""

import argparse
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from gyaradax.core.jax_config import enable_x64
from gyaradax.operators.precompute import stage_coefficients
from verification.landau import params
from verification.sbp_slab import evolve, periodic_geometry
from workflows.collisions.landau_run import (
    GRIDS,
    NU,
    WAVE_TIMES,
    label,
    parallel_mode,
    projected_wave,
)


def replay(out, me, nu):
    grid, ns = GRIDS[1], 17
    name = label(grid, me)
    matrix = np.load(out / f"K_{name}.npy")
    _, _, initial, diagnostics, root, _ = projected_wave(grid, me, matrix)
    _, profile = parallel_mode(ns)
    reduced = np.load(out / f"wave_{name}_{ns}.npz")
    dt = float(reduced["dt"][NU.index(nu)])
    steps = round(WAVE_TIMES[1] / dt)
    g = periodic_geometry(ns, 1, 1, 0.0, 0.0, *grid, 1 / (2 * np.pi))
    p = replace(params(me), coll_freq=nu)
    pre = stage_coefficients(g, p)
    o = pre.origin
    fm = o.fm
    y = (fm * (initial / root).reshape(fm.shape[:-1])[..., None] * profile)[..., None, None]

    def sample(f, _):
        coeff = (f[..., 0, 0] / fm).reshape(-1, ns) @ (o.surface * profile.conj())
        return evolve(f, g, p, pre, dt, steps), diagnostics @ (root * coeff)

    trace = np.asarray(jax.lax.scan(sample, y, None, length=len(WAVE_TIMES))[1])
    target = reduced["trace"][NU.index(nu)]
    error = abs(trace - target).max()
    print("full step", me, nu, steps, "maximum absolute error", error, flush=True)
    np.savez(out / f"replay_{me}_{nu}", trace=trace, target=target, dt=dt)
    np.testing.assert_allclose(trace, target, atol=1e-8, rtol=0)


if __name__ == "__main__":
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(jax.devices(), jax.default_backend(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Acoustic replay requires a GPU")
    replay(args.output, 0.25, 1.0)
    replay(args.output, 0.00027245, 0.01)
