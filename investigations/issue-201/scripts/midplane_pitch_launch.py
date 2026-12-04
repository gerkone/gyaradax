"""Time-step the midplane Gaussian-noise deck with either pitch-angle stencil."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from midplane_operator import midplane_operator
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.geometry import create_geometry, geometry_spec_from_input_dat
from gyaradax.io.gkw import parse_input_dat
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import gk_init
from gyaradax.solver.rk4 import gkstep_single


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stencil", choices=("production", "gyro-diffusion", "corrected"), default="production")
    stencil = parser.parse_args().stencil
    root = Path(__file__).resolve().parents[1]
    deck = str(root / "configs/midplane_pitch/input.dat")
    inp = parse_input_dat(deck)
    spec = replace(geometry_spec_from_input_dat(deck), vpar_max=inp["gridsize"]["vpmax"])
    geom = create_geometry(spec)
    params = replace(gkparams_from_input_and_geometry(deck, geom),
                     disable_per_ky_norm=True, mixed_precision=False,
                     coll_gyro_diffusion=stencil == "gyro-diffusion")
    df, geom, state = gk_init(geom, params)
    native = linear_precompute(geom, params)
    pre = native
    if stencil == "corrected":
        pre, ops = midplane_operator(geom, params, native)
    else:
        ops = create_ops(pre, backend="jax")

    @jax.jit
    def advance(df, state):
        def step(_, carry):
            f, st = carry
            f, _, st = gkstep_single(f, geom, params, st, pre, ops)
            return f, st
        return jax.lax.fori_loop(0, params.naverage, step, (df, state))

    phi = calculate_phi(geom, df, params=params, pre=pre)
    velocity_weight = (np.outer(geom["intvp"], geom["intmu"]) * float(geom["bn"][0])).reshape(df.shape)
    mass = velocity_weight / np.asarray(pre["fmaxwl"])
    response = np.asarray(pre["signz0"] / pre["tmp0"] * pre["fmaxwl"] * pre["bessel"])
    rows = []
    for block in range(inp["control"]["ntime"] + 1):
        if block:
            df, state = advance(df, state)
            phi = ops.compute_fields(df, geom, params, pre)[0]
        value = complex(np.asarray(phi).item())
        if not np.isfinite(value):
            raise ArithmeticError(f"Nonfinite potential at step {int(state.step)}")
        f = np.asarray(df)
        energy = 0.5 * np.vdot(f + response * value, mass * f).real
        rows.append((int(state.step), float(state.time), value.real, value.imag, abs(value), energy))
    label = "parallel-corrected" if stencil == "corrected" else stencil
    result = root / f"results/midplane-pitch-{label}.csv"
    with result.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("step", "time", "phi_real", "phi_imag", "potential_amplitude", "free_energy"))
        writer.writerows(rows)
    print(rows[0], rows[-1])


if __name__ == "__main__":
    main()
