"""Evolve the linear slow-mode seed on the matched cyclic CGYRO 3559 deck of N_RADIAL turns."""

import argparse
import csv
import sys
from dataclasses import replace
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
from gyaradax.operators.open_orbit import OpenOrbit, without_native_orbit
from gyaradax.operators.orbit import orbit_symmetric_part
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import _ensure_species_arrays


def matched_coefficients(directory, angle, geo, params):
    """Sample the single-harmonic metric, magnetic drift and radial upwind on GKW cells."""
    deck = {}
    for line in (directory / "input.cgyro.gen").read_text().splitlines():
        value, key = line.split()
        deck[key] = value
    turns = int(deck["N_RADIAL"])
    if turns % 2 == 0:
        raise ValueError("The 3559 benchmark requires an odd N_RADIAL")
    expected = dict(
        N_TOROIDAL=1, BOX_SIZE=1, NONLINEAR_FLAG=0, MACH=0, N_FIELD=2,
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
    if len(angle) != turns * nt or not np.isclose(q, geo["q"]) or not np.isclose(q, params.q):
        raise ValueError("The GKW and CGYRO chains must agree in turns, size and q")
    radial = np.arange(-(turns // 2), turns // 2 + 1)
    turn = np.floor((angle + np.pi) / (2 * np.pi)).astype(int)
    if not np.array_equal(turn, np.repeat(radial, nt)):
        raise ValueError("Expected three ordered GKW poloidal turns")
    # CGYRO's FP64 bin.cgyro.geo layout (cgyro_write_initdata).
    table = np.fromfile(directory / "bin.cgyro.geo", dtype=np.float64).reshape(13, nt)
    theta, bmag, rdrift, adrift, aprdrift, captheta = table[[0, 2, 5, 6, 7, 12]]
    nodes = (theta + 2 * np.pi * radial[:, None]).ravel()

    def sample(values):
        return CubicSpline(nodes, np.broadcast_to(values, (turns, nt)).ravel())(angle)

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
    symbol = (2 - 2 * np.cos(2 * np.pi * (turn + px0) / turns)) ** 3 / 60
    # E (1 + xi^2) and E xi^2 on the solver's velocity grid.
    vp2 = np.asarray(geo["vpgr"])[:, None, None] ** 2
    energy_pitch = 2 * (vp2 + np.asarray(geo["mugr"])[:, None] * geo["bn"])
    species = np.asarray(params.tmp) / np.asarray(params.signz)
    rate = (rmaj / np.sqrt(2) * species / species[0])[:, None, None, None]
    omega = rate * (energy_pitch * magnetic_drift + vp2 * pressure_drift)
    upwind = -abs(rate) * energy_pitch * abs(radial_drift) * symbol * turns / length
    upwind *= float(deck["UP_RADIAL"])
    wrap = np.exp(-2j * np.pi * turns * q)
    return kperp_sq, omega[..., None, None], upwind[..., None, None], wrap


def cyclic_streaming_rows(pre, wrap):
    """Replace the four open-end streaming rows by centered rows across the phase connection."""
    classes = np.asarray(pre["par_stencil_class"])
    ns = classes.shape[0]
    rows = np.array([0, 1, ns - 2, ns - 1])
    np.testing.assert_array_equal(classes.shape, (ns, 1, 1))
    np.testing.assert_array_equal(classes[rows, 0, 0], [0, 1, 3, 4])
    np.testing.assert_array_equal(classes[2:-2], 2)
    taps = []
    for offset in range(-2, 3):
        col = rows + offset
        inside = (col >= 0) & (col < ns)
        phase = (wrap ** np.floor_divide(col, ns)).reshape(1, 1, 1, -1, 1, 1)
        coefficients = []
        for key in ("s_upar_tab", "s_t7_tab"):
            table = np.asarray(pre[key])
            current = np.stack([table[..., r, classes[r, 0, 0], 4 + offset] for r in rows], axis=3)
            center = np.take(table[..., 2, 4 + offset], rows, axis=3)
            coefficients.append(center[..., None, None] * phase - (current * inside)[..., None, None])
        taps.append((col % ns, *coefficients))

    def apply(f, phi):
        gyro_phi = pre["bessel"] * phi
        return sum(kinetic * f[:, :, :, ix] + electric * gyro_phi[:, :, :, ix]
                   for ix, kinetic, electric in taps)

    return rows, apply


def make_advance(rhs, dt):
    """Compile fixed-step classical RK4."""
    @jax.jit
    def advance(x, count):
        def step(_, y):
            k1 = rhs(y)
            k2 = rhs(y + dt * k1 / 2)
            k3 = rhs(y + dt * k2 / 2)
            k4 = rhs(y + dt * k3)
            return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return jax.lax.fori_loop(0, count, step, x)

    return advance


def make_square(geo, params, pre, wrap):
    """Charge-weighted curvature square K^{-1}d on the chain.

    d = -M^{-1} B^* J B f with B the second difference over every triple, M the
    kinetic quadrature and J = M disp_par |dum2_par| / (12 ds) at the triple center.
    The triples wrap with the phase wrap, or are internal when wrap is None.
    K^{-1} retains L/(L+S) of the charge moment of d.
    """
    def axis(values, dim):
        shape = [1] * 6
        shape[dim] = -1
        return jnp.asarray(values).reshape(shape)

    species = axis(params.signz, 0) / axis(params.tmp, 0)
    w = (axis(geo["intvp"], 1) * axis(geo["intmu"], 2) * axis(params.de, 0) * axis(params.tmp, 0)
         / (abs(axis(geo["ffun"], 3)) * pre["fmaxwl"]))
    wk = w * params.disp_par * pre["abs_dum2_par"] / (12 * pre["sgr_dist"])
    weight = pre["phi_weight"]
    response = species * pre["fmaxwl"] * pre["bessel"]
    norm = jnp.sum(weight * response, axis=(0, 1, 2), keepdims=True)
    polarization = -pre["phi_diag"]
    if np.any(np.asarray(polarization) <= 0) or np.any(np.asarray(norm) <= 0):
        raise ValueError("The charge weight requires positive polarization and charge response")
    retained = polarization / (polarization + norm) - 1

    def triples(ext):
        return ext[:, :, :, :-2] - 2 * ext[:, :, :, 1:-1] + ext[:, :, :, 2:]

    if wrap is None:
        wk = wk[:, :, :, 1:-1]

        def second(x):
            return triples(x)

        def adjoint(q):
            return triples(jnp.pad(q, [(0, 0)] * 3 + [(2, 2)] + [(0, 0)] * 2))
    else:
        def second(x):
            return triples(jnp.concatenate([x[:, :, :, -1:] / wrap, x, x[:, :, :, :1] * wrap], axis=3))
        adjoint = second

    def damping(f):
        d = -adjoint(wk * second(f)) / w
        return d + response / norm * retained * jnp.sum(weight * d, axis=(0, 1, 2), keepdims=True)

    return damping, w, wk, second, adjoint


def make_rhs(geo, params, pre, wrap, omega, upwind, *, skew_orbit=False):
    """Physical linear RHS with CGYRO's drift and radial upwind, plus the charge-weighted square."""
    correct, metric, *_ = make_square(geo, params, pre, wrap)
    params = replace(params, disp_par=0.)
    pre = linear_precompute(geo, params)
    ops = create_ops(pre, backend="jax", mixed_precision=False)
    if wrap is not None:
        rows, defect = cyclic_streaming_rows(pre, wrap)
    drift_difference = omega - (pre["drift_x"] * pre["kx_b"] + pre["drift_y"] * pre["ky_b"])
    z_over_t = (pre["signz0"] / pre["tmp0"])[:, None, None, None, None, None]
    response = z_over_t * pre["fmaxwl"] * pre["bessel"]

    if skew_orbit and wrap is None:
        orbit = OpenOrbit(pre, metric, z_over_t * pre["fmaxwl"])
        pre = without_native_orbit(pre, pre)
    elif skew_orbit:
        charge = pre["phi_weight"]
        susceptibility = -pre["phi_diag"] + jnp.sum(charge * response, axis=(0, 1, 2))

        def potential_from_h(h):
            return jnp.sum(charge * h, axis=(0, 1, 2)) / susceptibility

        symmetric = orbit_symmetric_part(pre, metric, response, potential_from_h, wrap)

    def rhs(g):
        phi, apar = ops.compute_fields(g, geo, params, pre)[:2]
        f = g_to_f(g, apar, params, pre)
        rate = ops.linear_rhs_from_g(g, phi, geo, params, pre, apar=apar) + correct(f)
        if wrap is not None:
            rate = rate.at[:, :, :, rows].add(defect(f, phi))
        h = f + response * phi
        if skew_orbit:
            rate += orbit(h) if wrap is None else -symmetric(h)
        return rate - 1j * drift_difference * h + upwind * g

    return rhs


def fit_modes(g, advance, rhs, dt, samples, stride, rank, output):
    """Exact dynamic mode decomposition of the late evolution, checked against the RHS."""
    states = [np.asarray(g).ravel()]
    for _ in range(samples - 1):
        g = advance(g, stride)
        states.append(np.asarray(g).ravel())
    states = np.stack(states, axis=1)
    scale = np.linalg.norm(states, axis=0)
    # normalize out the dominant growth so later samples do not swamp the fit
    x, y = states[:, :-1] / scale[:-1], states[:, 1:] / scale[:-1]
    u, sigma, vh = np.linalg.svd(x, full_matrices=False)
    u, sigma, vh = u[:, :rank], sigma[:rank], vh[:rank]
    reduced = u.conj().T @ y @ vh.conj().T / sigma
    multipliers, vectors = np.linalg.eig(reduced)
    rates = np.log(multipliers) / (stride * dt)
    shape = g.shape
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gamma", "omega", "amplitude", "relative_rhs_residual"])
        amplitudes = np.linalg.lstsq(u @ vectors, x[:, -1], rcond=None)[0]
        for k in np.argsort(-rates.real):
            mode = jnp.asarray((u @ vectors[:, k]).reshape(shape))
            image = rhs(mode)
            residual = float(jnp.linalg.norm(image - rates[k] * mode) / jnp.linalg.norm(image))
            writer.writerow([rates[k].real, rates[k].imag, abs(amplitudes[k]), residual])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("grid", type=Path, help="Exported GKW grid with N_RADIAL turns")
    parser.add_argument("cgyro", type=Path, help="Corresponding FP64 CGYRO run directory")
    parser.add_argument("seed", type=Path, help="NPZ containing the mixed slow-mode seed g")
    parser.add_argument("--steps", type=int, nargs="+", default=[40000], help="Output steps")
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--skew-orbit", action="store_true", help="Balance orbit work against the parallel boundary flux")
    parser.add_argument("--closure", choices=["cyclic", "open"], default="cyclic",
                        help="CGYRO phase connection or open chain ends")
    parser.add_argument("--dmd", type=int, nargs=3, metavar=("SAMPLES", "STRIDE", "RANK"),
                        help="After the last output step, fit RANK modes to SAMPLES states STRIDE steps apart")
    parser.add_argument("--dmd-output", type=Path, help="CSV for the fitted modes")
    args = parser.parse_args()
    if min(args.steps) < 0 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps must be nonnegative and dt finite and positive")
    enable_x64()
    deck = dict(line.split()[::-1] for line in (args.cgyro / "input.cgyro.gen").read_text().splitlines())
    turns = int(deck["N_RADIAL"])
    coords = load_geom_dat_file(str(args.grid / "geom.dat"))
    cfg = OmegaConf.load(args.config)
    cfg.grid.ns = len(coords["Z"])
    cfg.grid.nperiod = (turns + 1) // 2
    cfg.geometry.sgr_dist = turns / cfg.grid.ns
    params = gkparams_from_config(cfg, backend="jax", mixed_precision=False)
    if params.non_linear:
        parser.error("the 3559 comparison requires a linear configuration")
    geo = _ensure_species_arrays(load_geometry(str(args.grid)), params)
    angle = np.unwrap(np.arctan2(coords["Z"], coords["R"] - 1)) - (turns - 1) * np.pi
    k_sq, omega, upwind, wrap = matched_coefficients(args.cgyro, angle, geo, params)
    native = linear_precompute(geo, params)
    factor = k_sq / np.asarray(native["kperp_sq"]).reshape(-1)
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError("Expected a positive single-harmonic metric scale in every cell")
    geo = dict(geo, little_g=geo["little_g"] * factor[:, None])
    pre = linear_precompute(geo, params)
    rhs = make_rhs(geo, params, pre, wrap if args.closure == "cyclic" else None,
                   omega, upwind, skew_orbit=args.skew_orbit)
    with np.load(args.seed) as seed:
        g = jnp.asarray(seed["g"], dtype=jnp.complex128)
    shape = np.broadcast_shapes(pre["bessel"].shape, pre["fmaxwl"].shape)
    pad = shape[3] - g.shape[3]
    if pad < 0 or pad % 2 or g.shape[:3] + g.shape[4:] != shape[:3] + shape[4:]:
        raise ValueError(f"Seed shape {g.shape} does not fit centrally into grid {shape}")
    # a shorter seed sits on the central turns of a longer chain
    g = jnp.pad(g, [(0, 0)] * 3 + [(pad // 2, pad // 2)] + [(0, 0)] * 2)
    advance = make_advance(rhs, args.dt)

    @jax.jit
    def measure(g):
        dg = rhs(g)
        rate = jnp.vdot(g, dg) / jnp.vdot(g, g)
        residual = jnp.linalg.norm(dg - rate * g) / jnp.linalg.norm(dg)
        return rate.real, rate.imag, residual

    writer = csv.writer(sys.stdout)
    writer.writerow(["time", "gamma", "omega", "relative_kinetic_residual"])
    previous = 0
    for step in sorted({0, *args.steps}):
        if step > previous:
            g = advance(g, step - previous)
            previous = step
        result = np.asarray(measure(g))
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite benchmark measurement at step {step}")
        writer.writerow([step * args.dt, *result])
        sys.stdout.flush()
    if args.dmd:
        fit_modes(g, advance, rhs, args.dt, *args.dmd, args.dmd_output)


if __name__ == "__main__":
    main()
