"""Run a periodic E1 wave using the archived solver and benchmark settings."""
import argparse
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("control", choices=["native", "charge-row", "centered-square", "zero", "inverse-r"])
    parser.add_argument("--beta-index", type=int, choices=(0, 1), default=1,
                        help="Index into the archived E1 beta list")
    parser.add_argument("--k-index", type=int, default=0,
                        help="Index into the archived E1 wavenumber list")
    parser.add_argument("--geometry", choices=["circular", "slab"], default="circular")
    parser.add_argument("--dt-safety", type=float, default=0.9)
    parser.add_argument("--t-end", type=float)
    args = parser.parse_args()
    sys.path[:0] = [str(args.archive.resolve() / "scripts/validation"), str(args.archive.resolve())]
    import electromagnetic as em
    import inverse_weight
    import kinetic
    from gyaradax.core.state import GKPre

    beta = em.E1["betas"][args.beta_index]
    if not 0 <= args.k_index < len(em.E1["kde"]):
        parser.error("--k-index outside the archived E1 grid")
    kde = em.E1["kde"][args.k_index]
    grid = em.E1_GRIDS["conv"]
    end = 0.9 * 2 * np.pi * np.sqrt(em.ME) * grid["nvpar"] / (2 * grid["vpmax"])
    damping = float(args.control != "zero")
    with ExitStack() as context:
        variant = "plain" if args.control in ("native", "zero") else "inverse_r"
        context.enter_context(patch.dict(os.environ, ISSUE201_VARIANT=variant))
        if args.control == "charge-row":
            import jax.numpy as jnp

            apply = inverse_weight.apply_inverse_r

            def damp_charge_row(geom, params, pre):
                pre, diagnostics = apply(geom, params, pre)
                # Apply the same receiving-row weight to D P as to D (I-P).
                weights = jnp.zeros_like(pre["dneu_ein"])
                return GKPre({**dict(pre.items()), "dneu_ein": weights}), diagnostics

            context.enter_context(patch.object(inverse_weight, "apply_inverse_r", damp_charge_row))
        if args.control == "centered-square":
            from dataclasses import replace

            from gyaradax.backends import _jax
            from gyaradax.operators.precompute import linear_precompute
            from centered_square import periodic_coefficients, periodic_square

            def prepare_square(geom, params, pre):
                off = linear_precompute(geom, replace(params, disp_par=0., disp_par_neutral=False))
                square = periodic_coefficients(geom, params, pre)
                return GKPre({**dict(pre.items()), **square, "s_upar_tab": off["s_upar_tab"]}), {}

            context.enter_context(patch.object(inverse_weight, "apply_inverse_r", prepare_square))
            context.enter_context(patch.object(_jax, "disp_neutral_term",
                                              lambda f, pre, maps: periodic_square(f, pre)))
        geom_params = {}
        if args.geometry == "slab":
            import gyaradax.geometry as geometry
            from gyaradax.geometry.registry import register_geometry_model
            from e1_uniform_geometry import E1Slab

            register_geometry_model(E1Slab())
            slab = partial(geometry.compute_geometry, geom_type=E1Slab.name)
            context.enter_context(patch.object(geometry, "compute_geometry", slab))
            geom_params.update(eps=0., shat=0.)
        run = kinetic.uniform_run(
            kde * np.sqrt(beta / em.ME), grid, end if args.t_end is None else args.t_end,
            2 * np.pi * np.sqrt(beta) / em.E1["samples_per_period"],
            em.SPECIES, False, beta=beta, init="electron_current", disp_par=damping,
            dt_safety=args.dt_safety, **geom_params,
        )
    np.savez_compressed(args.output, geometry=args.geometry, control=args.control, beta=beta, kde=kde, **run)
    print(args.control, em.fit_kaw(run["t"], run["apar"]), flush=True)


if __name__ == "__main__":
    main()
