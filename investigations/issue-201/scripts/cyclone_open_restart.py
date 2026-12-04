"""Evolve a saved undamped Cyclone harmonic under the driven open-flux RHS."""
import argparse
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.operators.fields import g_to_f
from open_orbit_budget import cyclone_harmonic


def setup(config, mode):
    geo, p, pre, ops, rest, orbit = cyclone_harmonic(config, mode)
    if any(v != 0 for v in (p.disp_x, p.disp_y, p.disp_vp)):
        raise ValueError("This restart measures the undamped deck")

    def evaluate(x):
        phi, apar, bpar = ops.compute_fields(x, geo, p, pre)
        f = g_to_f(x, apar, p, pre)
        h = orbit.conjugate(f, phi, bpar)
        dx = ops.linear_rhs(f, phi, geo, p, rest, apar=apar, bpar=bpar) + orbit(h)
        return dx, h, phi

    return evaluate, orbit.metric


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--step", type=float, default=.00025)
    parser.add_argument("--times", type=float, nargs="+", required=True)
    args = parser.parse_args()
    with np.load(args.state) as data:
        seed = jnp.asarray(data["df"])
        evaluate, metric = setup(args.config, int(data["mode"]))

    def advance_one(_, x):
        def stage(i, y):
            return x + args.step / (4 - i) * evaluate(y)[0]
        return jax.lax.fori_loop(0, 4, stage, x)

    @jax.jit
    def advance(x, steps):
        return jax.lax.fori_loop(0, steps, advance_one, x)

    @jax.jit
    def diagnostics(x):
        dx, h, phi = evaluate(x)
        dual = metric * h
        energy = jnp.vdot(dual, x).real / 2
        lam = jnp.vdot(dual, dx) / (2 * energy)
        return (energy, lam.real, lam.imag, jnp.linalg.norm(dx - lam*x)/jnp.linalg.norm(x),
                jnp.linalg.norm(phi))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["time", "energy_ratio", "energy_gamma", "omega", "absolute_rhs_defect", "phi_norm"])
    x = seed
    initial = float(diagnostics(x)[0])
    previous = 0
    for t in args.times:
        step = round(t / args.step)
        if step < previous or not np.isclose(step * args.step, t):
            parser.error("times must be increasing multiples of the timestep")
        x = advance(x, step - previous) if step > previous else x
        energy, *values = map(float, diagnostics(x))
        if not np.isfinite(energy) or energy <= 0:
            raise FloatingPointError((t, energy))
        writer.writerow([t, energy / initial, *values])
        sys.stdout.flush()
        previous = step


if __name__ == "__main__":
    main()
