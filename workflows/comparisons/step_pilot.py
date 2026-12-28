"""Reconstruct and run the STEP-EC-HD-v5 Figure 21 pilot from published tables."""

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from gyaradax import gkparams_from_config, prepare_solver
from gyaradax.core.config import ParallelClosure, SBPDamping
from gyaradax.diagnostics.diag import ModeData, mode_residuals
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.interop.case import (
    COLLISION_TERM_DEFAULTS,
    ELECTRON_MASS_DEUTERIUM,
    Case,
    Species,
    config_from_case,
)
from gyaradax.interop.cgyro.input import deck_text as cgyro_deck
from gyaradax.interop.cgyro.input import reference
from gyaradax.interop.gene.input import deck_text as gene_deck
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.sbp_parallel import _gyro_field, _kinetic_metric
from gyaradax.solver.cfl import estimate_linear_timestep

R_OVER_A = 2.0
RHO = 0.64


def pilot(branch, electron_gradient, ky_rhos=0.19, transfer_electron_drive=False):
    """Kennedy Table 2, supplemented by Giacomin Table 1 at the same SimDB surface."""
    hybrid = branch == "hybrid"
    species = tuple(
        Species(z, mass, temp, density, R_OVER_A * lt, R_OVER_A * ln)
        for z, mass, temp, density, lt, ln in (
            (1, 1, 1.03, 0.53, 1.82, 1.06),
            (1, 1.4975, 1.03, 0.47, 1.82, 0.99),
            (-1, ELECTRON_MASS_DEUTERIUM, 1, 1, 1.58, electron_gradient),
        )
    )
    if transfer_electron_drive:
        electron = species[-1]
        ion_pressure = sum(s.dens * s.temp for s in species[:-1])
        extra_rlt = electron.dens * electron.temp * electron.rlt / ion_pressure
        species = tuple(replace(s, rlt=s.rlt + extra_rlt) for s in species[:-1]) + (
            replace(electron, rlt=0.0),
        )
    case = Case(
        name=f"step_ec_hd_q35_{branch}",
        species=species,
        adiabatic=False,
        te_ad=1,
        ne_ad=1,
        model="miller",
        q=3.5,
        shat=1.2,
        eps=RHO / R_OVER_A,
        shape={
            "kappa": 2.56,
            "delta": 0.29,
            "dRmil": -0.40,
            "skappa": RHO * 0.06 / 2.56,
            "sdelta": RHO * 0.46 / math.sqrt(1 - 0.29**2),
        },
        beta=0.09,
        betaprime=R_OVER_A * -0.48,
        gradp_type="beta_prime",
        nlapar=True,
        nlbpar=hybrid,
        ns=64 if hybrid else 96,
        nkx=5 if hybrid else 65,
        nvpar=32 if hybrid else 64,
        nmu=24 if hybrid else 32,
        vpar_max=4,
        dissipation={"disp_par": 1.0, "disp_vp": 0.2, "disp_x": 0.0, "disp_y": 0.0},
    )
    units = reference(case, RHO)
    # ky uses the flux-based binormal convention: n=1 gives (q/r)*rho_s/(B_unit/B0).
    return replace(
        case,
        krhomax=ky_rhos * units.binormal,
        collisions={
            "freq_override": True,
            "freq": 0.03 * units.rate * math.sqrt(ELECTRON_MASS_DEUTERIUM),
            **dict.fromkeys(COLLISION_TERM_DEFAULTS, True),
        },
    ), units


def connected_chain(geom):
    plus, minus = (np.asarray(geom[k])[:, 1] for k in ("ixplus", "ixminus"))
    (first,) = np.flatnonzero(minus == -1)
    chain = []
    ix = first
    while ix >= 0 and len(chain) < len(plus):
        chain.append(ix)
        ix = plus[ix]
    if ix != -1 or len(chain) != len(plus):
        raise ValueError("Expected one open twist-and-shift chain at finite ky")
    return chain


def reference_decks(case, path):
    """Write independent inputs using the reference codes' own linear grids and collisions."""
    hybrid = case.nlbpar
    cgyro = cgyro_deck(
        case,
        rmin=RHO,
        native={
            "N_THETA": 32 if hybrid else 64,
            "N_RADIAL": 16 if hybrid else 64,
            "N_XI": 24 if hybrid else 96,
            "N_ENERGY": 12,
            "DELTA_T": 0.002,
            "MAX_TIME": 180 if hybrid else 600,
            "PRINT_STEP": 50,
            "AMP": 0.1 if hybrid else -0.1,
            "FREQ_TOL": 1e-4,
            "QUASINEUTRAL_FLAG": 0,
            "HIPREC_FLAG": 1,
        },
    )
    (path / "input.cgyro").write_text(cgyro)
    gene = gene_deck(
        case,
        minor_r=1 / R_OVER_A,
        native={
            "box": {
                "mu_grid_type": "eq_vperp",
                "nx0": 64,
                "nz0": 64 if hybrid else 96,
                "nv0": 32 if hybrid else 64,
                "nw0": 24 if hybrid else 32,
            },
            "general": {
                "init_cond": "alm" if hybrid else "almmt",
                "collision_op": "sugama",
                "coll_cons_model": "nakata",
                "coll_on_h": True,
                "coll_f_fm_on": True,
                "coll_FLR": True,
                "check_qn_gradients": False,
                "simtimelim": (180 if hybrid else 600) / R_OVER_A,
            },
        },
    )
    (path / "parameters").write_text(gene)


def mode_estimator(solver, rate_unit):
    """Measure one finite-ky eigenpair in the energy metric and each physical channel."""
    p, pre, geom = solver.params, solver.pre, solver.geometry
    mass, fz = _kinetic_metric(geom, p, pre.species.fmaxwl)
    weight = mass * (pre.sbp.norm if pre.sbp is not None else pre.grid.sgr_dist)

    def observe(x, phi, apar, bpar):
        f = g_to_f(x, apar, p, pre)
        h = f + fz * _gyro_field(phi, bpar, pre)
        fields = {"phi": phi[..., 1], "apar": apar[..., 1]}
        if bpar is not None:
            fields["bpar"] = bpar[..., 1]
        return ModeData((x[..., 1],), (f[..., 1],), (h[..., 1],), fields)

    @jax.jit
    def estimate(df):
        rhs, *fields = solver.ops.linear_stage(df, geom, p)
        state = observe(df, *fields)
        rate = observe(rhs, *_compute_fields(rhs, geom, p, pre))
        value, residuals = mode_residuals(state, rate, (weight[..., 0],))
        return value / rate_unit, residuals

    return estimate


def check_extended_mode(cfg, df, turns, units, path, tolerance):
    """Test a short-chain eigenvector against the entire longer-chain RHS, including its tails."""
    extra = turns - cfg.grid.nkx
    cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg.grid.nkx = turns
    geom = compute_geometry_from_config(cfg)
    cfg.geometry.kxmax = float(geom["kxmax"])
    extended = prepare_solver(geom, gkparams_from_config(cfg))
    pad = [(0, 0)] * df.ndim
    pad[-2] = (extra // 2, extra // 2)
    value, residuals = mode_estimator(extended, units.rate)(jnp.pad(df, pad))
    result = {
        "turns": turns,
        "gamma": float(value.real),
        "phase_rate": float(value.imag),
        "residuals": {k: float(v) for k, v in residuals.items()},
    }
    passed = None if tolerance is None else max(result["residuals"].values()) < tolerance
    result["passed"] = passed
    (path / "extended-mode.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return passed


def mode_window(branch, even, observed, fitted, errors, tolerance, streak):
    """Track consecutive windows with consistent fields, rates and branch parity."""
    phi, apar = even
    parity = phi > 0.5 > apar if branch == "hybrid" else phi < 0.5 < apar
    mismatch = observed - fitted
    largest = max(*errors, abs(mismatch.real), abs(mismatch.imag))
    passed = tolerance is not None and parity and largest < tolerance
    return parity, streak + 1 if passed else 0


def configuration(args):
    """Resolve the STEP case and solver settings before generating any output."""
    case, units = pilot(
        args.branch, args.electron_gradient, args.ky_rhos, args.transfer_electron_drive
    )
    if args.grid:
        ns, nkx, nvpar, nmu = args.grid
        if ns < 8 or nkx % 2 != 1 or min(nkx, nvpar, nmu) < 1:
            raise ValueError("Expected ns >= 8, positive grid sizes and odd nkx")
        case = replace(case, ns=ns, nkx=nkx, nvpar=nvpar, nmu=nmu)
    if args.check_turns is not None and (args.check_turns <= case.nkx or args.check_turns % 2 == 0):
        raise ValueError(f"--check-turns must be odd and larger than nkx={case.nkx}")
    cfg = OmegaConf.create(config_from_case(case))
    if args.parallel_closure != ParallelClosure.NATIVE:
        del cfg.solver.disp_par
    cfg.solver.update(
        {
            "finit": "noise",
            "backend": args.backend,
            "mixed_precision": False,
            "linear_arith": "fp64",
            "parallel_closure": args.parallel_closure,
            "sbp_damping": args.sbp_damping,
            "naverage": args.steps,
            "n_steps": args.steps * args.windows,
        }
    )
    return case, units, cfg


def run(args):
    case, units, cfg = configuration(args)
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    reference_decks(case, path)
    geom = compute_geometry_from_config(cfg)
    # Native geometry supplies the actual Miller midplane wavenumber normalization.
    cfg.geometry.update({k: float(geom[k]) for k in ("kthnorm", "kxmax", "kymax")})
    solver = prepare_solver(geom, gkparams_from_config(cfg))
    dt = float(estimate_linear_timestep(solver.pre, solver.params)) * args.dt_factor
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError(f"Unusable timestep estimate {dt}")
    cfg.solver.dt = dt
    OmegaConf.save(cfg, path / "config.yaml")
    solver = replace(solver, params=replace(solver.params, dt=dt))
    print(
        f"{jax.devices()}  ops={type(solver.ops).__name__}  dt={dt:.8g}  shape={solver.shape} "
        f"{solver.params.numerics.parallel} strength={solver.params.numerics.parallel_disp}",
        flush=True,
    )
    state = solver.initialize(seed=args.seed)
    chain = connected_chain(geom)
    # R/Rref = 1 + eps cos(theta + asin(delta) sin(theta)) on this symmetric Miller surface.
    s = np.asarray(geom["sgrid"])
    angle = np.linspace(0, np.pi, 16385)
    radius = np.cos(angle + np.arcsin(case.shape["delta"]) * np.sin(angle))
    theta = np.sign(s) * np.interp(
        (np.asarray(geom["rfun"]) - 1) / case.eps, radius[::-1], angle[::-1]
    )
    offsets = np.arange(len(chain)) - chain.index(int(geom["ixzero"]))
    theta = (theta + 2 * np.pi * offsets[:, None]).ravel()

    def profiles(state):
        phi, apar, _ = _compute_fields(state.df, solver.geometry, solver.params, solver.pre)
        return tuple(np.asarray(f[:, :, 1])[:, chain].T.ravel() for f in (phi, apar))

    operator_estimate = mode_estimator(solver, units.rate)
    channels = ["mixed", "physical", "energy", "phi", "apar"] + (["bpar"] if case.nlbpar else [])
    streak = 0
    previous, _ = profiles(state)
    previous_time = 0.0
    with (path / "windows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "t_cs_over_a",
                "gamma_a_over_cs",
                "phase_rate_a_over_cs",
                "profile_overlap",
                "phi_even_fraction",
                "apar_even_fraction",
                "accumulated_norm_factor",
                "rhs_gamma",
                "rhs_phase_rate",
                *(f"{key}_residual" for key in channels),
                "parity_match",
                "passing_windows",
                "converged",
            ]
        )
        for i in range(args.windows):
            state = solver.run(state, steps=args.steps).state
            phi, apar = profiles(state)
            time = float(state.time_state.time) / units.time
            gamma = float(state.time_state.last_growth_rate[1]) / units.rate
            projection = np.vdot(previous, phi)
            phase_rate = np.angle(projection) / (time - previous_time)
            overlap = abs(projection) / (np.linalg.norm(previous) * np.linalg.norm(phi))
            even = [
                np.linalg.norm(f + f[::-1]) ** 2 / (4 * np.linalg.norm(f) ** 2) for f in (phi, apar)
            ]
            row = [time, gamma, phase_rate, overlap, *even]
            if not np.all(np.isfinite(row)):
                raise FloatingPointError(f"Nonfinite STEP fields or rates at t={time}")
            value, residuals = operator_estimate(state.df)
            value = complex(value)
            errors = [float(residuals[key]) for key in channels]
            if not np.isfinite(value) or not np.isfinite(errors).all():
                raise FloatingPointError(f"Nonfinite operator estimate at t={time}")
            parity, streak = mode_window(
                args.branch,
                even,
                complex(gamma, phase_rate),
                value,
                errors,
                args.mode_tolerance,
                streak,
            )
            converged = streak >= args.mode_windows
            writer.writerow(
                [
                    *row,
                    float(state.time_state.accumulated_norm_factor[1]),
                    value.real,
                    value.imag,
                    *errors,
                    parity,
                    streak,
                    converged,
                ]
            )
            stream.flush()
            np.savez(path / "fields.npz", theta=theta, phi=phi, apar=apar, t_cs_over_a=time)
            if i == 0 or i + 1 == args.windows or converged:
                print(
                    f"window={i + 1} t={time:.6g} gamma={gamma:.6g} phase={phase_rate:.6g} "
                    f"energy_residual={float(residuals['energy']):.6g} parity={parity} converged={converged}",
                    flush=True,
                )
            if converged:
                break
            previous, previous_time = phi, time
    extended = None
    if args.check_turns is not None:
        extended = check_extended_mode(
            cfg, state.df, args.check_turns, units, path, args.mode_tolerance
        )
    return converged, extended


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("hybrid", "mtm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--electron-gradient", type=float, choices=(1.03, 1.06), default=1.06)
    parser.add_argument("--ky-rhos", type=float, default=0.19)
    parser.add_argument(
        "--transfer-electron-drive",
        action="store_true",
        help="Set the electron temperature gradient to zero and keep total kinetic pressure gradient fixed",
    )
    parser.add_argument("--backend", choices=("jax", "cuda"), default="jax")
    parser.add_argument(
        "--parallel-closure",
        default=ParallelClosure.SBP_4_2_LINKED.value,
        choices=list(ParallelClosure),
    )
    parser.add_argument("--sbp-damping", choices=list(SBPDamping), default="curvature")
    parser.add_argument("--grid", nargs=4, type=int, metavar=("NS", "NKX", "NVPAR", "NMU"))
    parser.add_argument("--dt-factor", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=32, help="steps per observation")
    parser.add_argument("--windows", type=int, required=True)
    parser.add_argument(
        "--mode-tolerance",
        type=float,
        help="Require all relative residuals and both absolute field-rate errors "
        "in paper units below this tolerance, with the requested parity",
    )
    parser.add_argument(
        "--mode-windows",
        type=int,
        default=5,
        help="consecutive passing windows required to stop (default 5)",
    )
    parser.add_argument("--check-turns", type=int, help="test the final mode on this wider chain")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not (math.isfinite(args.ky_rhos) and args.ky_rhos > 0):
        parser.error("ky-rhos must be finite and positive")
    if min(args.windows, args.steps, args.mode_windows) < 1 or not 0 < args.dt_factor <= 1:
        parser.error("windows and steps must be positive and 0 < dt-factor <= 1")
    if args.mode_tolerance is not None and not (
        math.isfinite(args.mode_tolerance) and args.mode_tolerance > 0
    ):
        parser.error("mode-tolerance must be finite and positive")
    converged, extended = run(args)
    if args.mode_tolerance is None:
        return 0
    return int(not converged or (args.check_turns is not None and not extended))


if __name__ == "__main__":
    raise SystemExit(main())
