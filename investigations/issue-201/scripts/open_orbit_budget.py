"""Measure native and corrected orbit work on saved single-harmonic kinetic states."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.open_orbit import OpenOrbit, without_native_orbit
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import gk_from_config
from gyaradax.solver.eigenvalue import _slice_ky_geometry


def cyclone_harmonic(config, mode):
    """Assemble native and open-flux orbit terms on one undamped harmonic."""
    _, geo, p, _, _ = gk_from_config(str(config), backend="jax", mixed_precision=False)
    geo = _slice_ky_geometry(geo, mode)
    if p.disp_par != 0:
        raise ValueError("This diagnostic requires disp_par=0")
    pre = linear_precompute(geo, p)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    other = without_native_orbit(pre, pre)

    def species(x):
        return jnp.asarray(x).reshape(-1, 1, 1, 1, 1, 1)

    mass = (species(p.de * p.tmp) * geo["intvp"].reshape(1, -1, 1, 1, 1, 1)
            * geo["intmu"].reshape(1, 1, -1, 1, 1, 1) / (abs(geo["ffun"].reshape(-1, 1, 1)) * pre["fmaxwl"]))
    orbit = OpenOrbit(pre, mass, species(p.signz / p.tmp) * pre["fmaxwl"])

    return geo, p, pre, ops, other, orbit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("states", type=Path, nargs="+", help="NPZ with df and mode (ky index)")
    parser.add_argument("--check-undriven", action="store_true",
                        help="also verify that removing gradients leaves only skew magnetic drift outside the orbit")
    args = parser.parse_args()
    with np.load(args.states[0]) as data:
        mode = int(data["mode"])
    geo, p, pre, ops, other, orbit = cyclone_harmonic(args.config, mode)

    if args.check_undriven:
        undriven = replace(p, rln=jnp.zeros_like(p.rln), rlt=jnp.zeros_like(p.rlt))
        pre0 = linear_precompute(geo, undriven)
        rest0 = without_native_orbit(pre0, pre0)
        ops0 = create_ops(pre0, backend="jax", mixed_precision=False)
        rng = np.random.default_rng(201)
        shape = np.broadcast_shapes(orbit.mass.shape, pre["bessel"].shape)
        probe = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / jnp.sqrt(orbit.mass)
        phi, apar, bpar = ops0.compute_fields(probe, geo, undriven, pre0)
        f = g_to_f(probe, apar, undriven, pre0)
        rest = ops0.linear_rhs(f, phi, geo, undriven, rest0, apar=apar, bpar=bpar)
        omega = pre0["drift_x"] * pre0["kx_b"] + pre0["drift_y"] * pre0["ky_b"]
        expected = -1j * omega * orbit.conjugate(f, phi, bpar)
        norm = jnp.sqrt(orbit.metric)
        defect = float(jnp.linalg.norm(norm * (rest - expected)) / jnp.linalg.norm(norm * expected))
        np.testing.assert_allclose(defect, 0, atol=1e-12)
        print(f"Zero-gradient remaining RHS vs magnetic drift, relative defect {defect:.3e}", file=sys.stderr)

    @jax.jit
    def measure(g):
        phi, apar, bpar = ops.compute_fields(g, geo, p, pre)
        f = g_to_f(g, apar, p, pre)
        h = orbit.conjugate(f, phi, bpar)
        denominator = jnp.vdot(orbit.metric * h, g).real

        def work(rate):
            return jnp.vdot(orbit.metric * h, rate).real / denominator

        native = ops.linear_rhs(f, phi, geo, p, pre, apar=apar, bpar=bpar)
        rest = ops.linear_rhs(f, phi, geo, p, other, apar=apar, bpar=bpar)
        flux = orbit.face_losses(h).sum(axis=0) / denominator
        updated = orbit(h)
        return jnp.array([work(native), work(native - rest), work(updated), *flux, work(rest + updated)])

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["checkpoint", "native_total", "native_orbit", "corrected_orbit", "outgoing_flux",
                     "weak_inflow_loss", "corrected_total", "balance_error"])
    for path in args.states:
        with np.load(path) as data:
            if int(data["mode"]) != mode:
                parser.error("all states must have the same ky index")
            row = np.asarray(measure(jnp.asarray(data["df"])))
        defect = abs(sum(row[2:5]))
        np.testing.assert_allclose(defect, 0, atol=1e-10 * max(1., abs(row[2])))
        writer.writerow([path.stem, *row, defect])


if __name__ == "__main__":
    main()
