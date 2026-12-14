"""Separate isolated acoustic eigenmodes from the finite-time C6 transient."""

import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve
from scipy.linalg import eig

from gyaradax.core.jax_config import enable_x64
from scripts.validation import landau_reference as ref
from scripts.validation.landau_run import (
    GRIDS,
    MASS,
    NU,
    label,
    parallel_mode,
    projected_wave,
    sound,
)


@lru_cache(maxsize=60)
def candidate(out, me, nu, order):
    """Select the largest projection on a travelling fluid sound perturbation."""
    k = np.load(out / f"reference_{me}_{order}.npy")
    q, collision, adv = ref.acoustics(k, me, order)
    values, vectors = eig(adv - 1j * nu * collision)
    launch, _ = sound(me, order)
    overlap = abs(launch @ q @ vectors) / np.linalg.norm(launch)
    i = overlap.argmax()
    return values[i], overlap[i]


@jax.jit
def inverse_iteration(a, shift, h):
    """Find a nearby finite-grid eigenpair. Check residual and overlap separately."""
    factor = lu_factor(a - shift * jnp.eye(len(h)))

    def step(_, v):
        y = lu_solve(factor, v)
        return y / jnp.linalg.norm(y)

    v = jax.lax.fori_loop(0, 24, step, h.astype(complex))
    av = a @ v
    omega = jnp.vdot(v, av)
    return omega, jnp.linalg.norm(av - omega * v), abs(h @ v) / jnp.linalg.norm(h)


def run(out, grid, me, ns):
    name = label(grid, me)
    matrix = np.load(out / f"K_{name}.npy")
    k, adv, h, _, _, _ = projected_wave(grid, me, matrix)
    wavenumber, _ = parallel_mode(ns)
    rows = []
    for nu in NU:
        targets, scores = map(
            np.array, zip(*(candidate(out, me, nu, degree) for degree in (18, 22, 26)))
        )
        value, residual, overlap = map(
            np.asarray, inverse_iteration(wavenumber * adv - 1j * nu * k, targets[-1], h)
        )
        print(
            name,
            nu,
            "reference",
            targets,
            "measured",
            value,
            "residual",
            residual,
            "overlap",
            overlap,
            flush=True,
        )
        rows.append((targets, scores, value, residual, overlap))
    np.savez(
        out / f"modes_{name}_{ns}",
        nu=NU,
        **{
            key: np.stack(col)
            for key, col in zip(
                ("reference", "scores", "measured", "residual", "overlap"), zip(*rows)
            )
        },
    )


if __name__ == "__main__":
    enable_x64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grids", nargs="+", type=int, default=[0, 1, 2, 3, 6, 8, 9])
    args = parser.parse_args()
    print(jax.devices(), jax.default_backend(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Acoustic campaign requires a GPU")
    for me in MASS:
        for i in args.grids:
            run(args.output, GRIDS[i], me, 33)
