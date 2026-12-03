"""Measure the Waltz beta branch on an exported GKW open-chain grid."""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmark_3559 import make_advance
from centered_square import inverse_weight, scalar_square
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.io.gkw import load_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.open_orbit import OpenOrbit, without_native_orbit
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import gk_init


def run(args):
    geo = load_geometry(str(args.deck.parent))
    p = gkparams_from_input_and_geometry(str(args.deck), geo, backend="jax", mixed_precision=False)
    if p.nlbpar or p.adiabatic_electrons or not p.nlapar:
        raise ValueError("Expected the kinetic Waltz A-parallel deck")
    x, geo, _ = gk_init(geo, replace(p, finit="cosine2"))
    pre = linear_precompute(geo, p)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    center = pre["par_stencil_class"] == 2
    ns = x.shape[3]
    np.testing.assert_array_equal(center.ravel(), (np.arange(ns) >= 2) & (np.arange(ns) < ns - 2))

    def axis(a, i):
        shape = [1] * 6
        shape[i] = -1
        return jnp.reshape(a, shape)

    if args.model != "native":
        mass = (axis(geo["intvp"], 1) * axis(geo["intmu"], 2) * axis(p.de * p.tmp, 0)
                / (axis(abs(geo["ffun"]), 3) * pre["fmaxwl"]))
        maxwell = axis(p.signz / p.tmp, 0) * pre["fmaxwl"]
        response = maxwell * pre["bessel"]
        kappa = p.disp_par * pre["abs_dum2_par"] / (12 * pre["sgr_dist"])
        off = replace(p, disp_par=0.)
        offpre = linear_precompute(geo, off)
        offops = create_ops(offpre, backend="jax", mixed_precision=False)
    if args.model == "open-flux":
        orbit = OpenOrbit(pre, mass, maxwell)
        pre = without_native_orbit(pre, offpre)
        offpre = without_native_orbit(offpre, offpre)

    def rhs(g):
        phi, apar, _ = ops.compute_fields(g, geo, p, pre)
        f = g_to_f(g, apar, p, pre)
        native = ops.linear_rhs(f, phi, geo, p, pre, apar=apar)
        if args.model == "native":
            return native
        raw = scalar_square(f, mass, kappa, periodic=False)
        damping = inverse_weight(raw, response, pre["phi_weight"], -pre["phi_diag"])
        corrected = jnp.where(center, offops.linear_rhs(f, phi, geo, off, offpre, apar=apar) + damping, native)
        if args.model == "open-flux":
            corrected += orbit(orbit.conjugate(f, phi))
        return corrected

    advance = make_advance(rhs, args.dt)
    previous = 0
    times = (4, 8, 16, 24, 32, 48, 64)
    if np.isclose(p.beta, .005):
        times += (96, 120)
    if args.smoke:
        times = (args.dt,)
    for time in times:
        step = round(time / args.dt)
        x = advance(x, step - previous)
        previous = step
        phi, apar, _ = ops.compute_fields(x, geo, p, pre)
        dx = rhs(x)
        dphi = ops.compute_fields(dx, geo, p, pre)[0]
        rate = complex(jnp.vdot(phi, dphi) / jnp.vdot(phi, phi))
        residual = float(jnp.linalg.norm(dx - rate * x) / jnp.linalg.norm(dx))
        if not np.isfinite(residual):
            raise FloatingPointError((time, rate, residual))
        print(time, rate, residual, flush=True)
    np.savez(args.output, phi=phi, apar=apar, rate=rate, residual=residual, t=time, dt=args.dt,
             model=args.model, beta=p.beta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", type=Path)
    parser.add_argument("model", choices=("native", "corrected", "open-flux"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--dt", type=float, default=.002)
    parser.add_argument("--smoke", action="store_true")
    jax.config.update("jax_enable_x64", True)
    run(parser.parse_args())
