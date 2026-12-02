"""Evolve the linear slow-mode seed on the matched three-turn CGYRO 3559 deck."""

import argparse
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from scipy.interpolate import CubicSpline

from gyaradax.backends import create_ops
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import gkparams_from_config
from gyaradax.io.gkw import load_geom_dat_file, load_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays
from scripts.issue201_charge_filter import make_advance, make_charge_correction

from .packet_end_return import end_defect


def matched_coefficients(directory, angle, geo, params):
    """Sample the single-harmonic metric, magnetic drift and radial upwind on GKW cells."""
    deck = {}
    for line in (directory / "input.cgyro.gen").read_text().splitlines():
        value, key = line.split()
        deck[key] = value
    expected = dict(
        N_RADIAL=3, N_TOROIDAL=1, BOX_SIZE=1, NONLINEAR_FLAG=0, MACH=0, N_FIELD=2,
        N_SPECIES=2, AE_FLAG=0, UP_ALPHA=0, NUP_RADIAL=3, HIPREC_FLAG=1,
    )
    for key, value in expected.items():
        if float(deck[key]) != value:
            raise ValueError(f"The 3559 benchmark requires {key}={value}")
    nt = int(deck["N_THETA"])
    equilibrium = np.loadtxt(directory / "out.cgyro.equilibrium")
    rmin, rmaj, q, shear = equilibrium[:4]
    if q <= 0 or shear * float(deck["BTCCW"]) * float(deck["IPCCW"]) <= 0:
        raise ValueError("Expected the positive-q 3559 radial connection")
    if len(angle) != 3 * nt or not np.isclose(q, geo["q"]) or not np.isclose(q, params.q):
        raise ValueError("The GKW and CGYRO three-turn grids must agree in size and q")
    radial = np.arange(-1, 2)
    turn = np.floor((angle + np.pi) / (2 * np.pi)).astype(int)
    if not np.array_equal(turn, np.repeat(radial, nt)):
        raise ValueError("Expected three ordered GKW poloidal turns")
    # CGYRO's FP64 bin.cgyro.geo layout (cgyro_write_initdata).
    table = np.fromfile(directory / "bin.cgyro.geo", dtype=np.float64).reshape(13, nt)
    theta, bmag, rdrift, adrift, aprdrift, captheta = table[[0, 2, 5, 6, 7, 12]]
    nodes = (theta + 2 * np.pi * radial[:, None]).ravel()

    def sample(values):
        return CubicSpline(nodes, np.broadcast_to(values, (3, nt)).ravel())(angle)

    px0 = float(deck["PX0"])
    px = radial[:, None] + px0
    length = abs(rmin / (shear * q))
    ktheta = q / rmin
    k_squared = float(deck["KY"]) ** 2 * ((2 * np.pi * shear * px + bmag * captheta) ** 2 + bmag**2)
    # b_gs2 = B_ref/B_unit. Convert (k rho_s)^2 to (k rho_ref)^2.
    b_gs2 = equilibrium[45]
    kperp_sq = sample(k_squared) * 2 / b_gs2**2
    magnetic_drift = sample(ktheta * adrift + 2 * np.pi * px / length * rdrift)
    pressure_drift = sample(ktheta * aprdrift)
    radial_drift = CubicSpline(
        np.r_[theta, theta[0] + 2 * np.pi], np.r_[rdrift, rdrift[0]], bc_type="periodic",
    )(angle)
    symbol = (2 - 2 * np.cos(2 * np.pi * (turn + px0) / 3)) ** 3 / 60
    # E (1 + xi^2) and E xi^2 on the solver's velocity grid.
    vp2 = np.asarray(geo["vpgr"])[:, None, None] ** 2
    energy_pitch = 2 * (vp2 + np.asarray(geo["mugr"])[:, None] * geo["bn"])
    species = np.asarray(params.tmp) / np.asarray(params.signz)
    rate = (rmaj / np.sqrt(2) * species / species[0])[:, None, None, None]
    omega = rate * (energy_pitch * magnetic_drift + vp2 * pressure_drift)
    upwind = -abs(rate) * energy_pitch * abs(radial_drift) * symbol * 3 / length
    upwind *= float(deck["UP_RADIAL"])
    wrap = np.exp(-2j * np.pi * 3 * q)
    return kperp_sq, omega[..., None, None], upwind[..., None, None], wrap


def make_rhs(geo, params, pre, wrap, omega, upwind):
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    correct = make_charge_correction(geo, params, pre)
    rows, defect = end_defect(params, pre, wrap)
    drift_difference = omega - (pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"])
    z_over_t = (pre["signz0"] / pre["tmp0"])[:, None, None, None, None, None]
    response = z_over_t * pre["fmaxwl"] * pre["bessel"]

    def rhs(g):
        phi, apar = ops.compute_fields(g, geo, params, pre)[:2]
        f = g_to_f(g, apar, params, pre)
        rate = ops.linear_rhs_from_g(g, phi, geo, params, pre, apar=apar) + correct(f)
        rate = rate.at[:, :, :, rows].add(defect(f, phi))
        return rate - 1j * drift_difference * (f + response * phi) + upwind * g

    return rhs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("grid", type=Path, help="Exported three-turn GKW grid")
    parser.add_argument("cgyro", type=Path, help="Corresponding FP64 CGYRO run directory")
    parser.add_argument("seed", type=Path, help="NPZ containing the mixed slow-mode seed g")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--dt", type=float, default=0.002)
    args = parser.parse_args()
    if args.steps < 0 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps must be nonnegative and dt finite and positive")
    enable_x64()
    params = gkparams_from_config(OmegaConf.load(args.config), backend="jax", mixed_precision=False)
    if params.non_linear:
        parser.error("the 3559 comparison requires a linear configuration")
    geo = _ensure_species_arrays(load_geometry(str(args.grid)), params)
    coords = load_geom_dat_file(str(args.grid / "geom.dat"))
    angle = np.unwrap(np.arctan2(coords["Z"], coords["R"] - 1)) - 2 * np.pi
    k_sq, omega, upwind, wrap = matched_coefficients(args.cgyro, angle, geo, params)
    native = linear_precompute(geo, params)
    factor = k_sq / np.asarray(native["kperp_sq"]).reshape(-1)
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError("Expected a positive single-harmonic metric scale in every cell")
    geo = dict(geo, little_g=geo["little_g"] * factor[:, None])
    pre = linear_precompute(geo, params)
    rhs = make_rhs(geo, params, pre, wrap, omega, upwind)
    with np.load(args.seed) as seed:
        g = jnp.asarray(seed["g"], dtype=jnp.complex128)
    shape = np.broadcast_shapes(pre["bessel"].shape, pre["fmaxwl"].shape)
    if g.shape != shape:
        raise ValueError(f"Seed shape {g.shape} differs from grid {shape}")
    advance = make_advance(rhs, args.dt)

    @jax.jit
    def measure(g):
        dg = rhs(g)
        rate = jnp.vdot(g, dg) / jnp.vdot(g, g)
        residual = jnp.linalg.norm(dg - rate * g) / jnp.linalg.norm(dg)
        return rate.real, rate.imag, residual

    writer = csv.writer(sys.stdout)
    writer.writerow(["time", "gamma", "omega", "relative_kinetic_residual"])
    for step in sorted({0, args.steps}):
        if step:
            g = advance(g, step)
        result = np.asarray(measure(g))
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite benchmark measurement at step {step}")
        writer.writerow([step * args.dt, *result])
        sys.stdout.flush()


if __name__ == "__main__":
    main()
