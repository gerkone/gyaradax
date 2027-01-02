"""Set up a single finite binormal mode for evolution and spectral checks."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
from omegaconf import OmegaConf

from gyaradax.core.params import gkparams_from_config, load_config
from gyaradax.geometry.geom import compute_geometry_from_config
from gyaradax.interop.case import case_from_config, config_from_case
from gyaradax.solver.krylov import slice_ky_geometry
from verification.__main__ import provenance
from verification.staggered import Nodal
from workflows.comparisons import step

from .core.velocity import quadrature
from .timestep import stability_limit

CASES = ("543", "775", "cbc_ad", "cbc_ke", "mtm", "hybrid")
COMPARISONS = Path(step.__file__).parent


def configuration(name, grid, archive):
    """Select one physical binormal mode and keep the original twist per turn."""
    ns, nx, nv, nm = grid
    comparison = {}
    if name in ("543", "775"):
        cfg = load_config(archive / "decks" / f"iteration_{name}.yaml")
        cfg.grid.krhomax *= 2 / (cfg.grid.nky - 1)
        directory = archive / "gene" / "lin"
        metadata = json.loads((directory / "meta_c3.json").read_text())
        for tag in ("z18_h0", "z18", "z36"):
            key = f"{name}_ky02_c3_{tag}"
            source = directory / key
            meta = metadata[key]
            if not np.isclose(meta["kthrho"], cfg.grid.krhomax) or meta["chain"] != 3:
                raise ValueError(f"Unexpected reference mode in {key}")
            if (source / "GENE.finished").exists():
                _, gamma, phase = np.loadtxt(source / "omega.dat")
                comparison[key] = {
                    "gamma": gamma * meta["rate"],
                    "phase_rate": phase * meta["rate"],
                    "hyp_z": meta["hyp_z"],
                    "hyp_v": meta["hyp_v"],
                }
    elif name.startswith("cbc"):
        data = json.loads((COMPARISONS / "crosscode_results.json").read_text())["linear"][name]
        cfg = load_config(COMPARISONS / "cyclone_kinetic_miller.yaml")
        if name == "cbc_ad":
            case = case_from_config(cfg)
            case = replace(
                case, species=case.species[:1], adiabatic=True, beta=0.0, nlapar=False, nlbpar=False
            )
            cfg = OmegaConf.create(config_from_case(case))
        cfg.grid.krhomax = data["kthrho"][3]
        for code in ("GENE", "GX", "CGYRO", "GKW"):
            row = data[code]
            comparison[code] = {
                "gamma": row["gamma"][3],
                "phase_rate": row["omega"][3],
                "drift": row["drift"][3],
            }
    else:
        case, units = step.pilot(name, 1.06)
        cfg = OmegaConf.create(config_from_case(case))
        cfg.collisions.update(mom_conservation=False, ene_conservation=False)
        comparison = {
            "ky_rhos": case.krhomax / units.binormal,
            "rate_divisor": units.rate,
            "source": "STEP reconstructed pilot, docs/validation/step-section-7-plan.md",
        }
    cfg.run.name = name
    cfg.grid.update(ns=ns, nkx=nx, nvpar=nv, nmu=nm, nperiod=1, nky=2, ikxspace=1)
    cfg.solver.pop("disp_par", None)
    cfg.solver.update(
        non_linear=False,
        backend="jax",
        mixed_precision=False,
        linear_arith="fp64",
        parallel_closure="sbp_4_2_linked",
        sbp_origin="frozen",
        sbp_disp=0.0,
        disp_x=0.0,
        disp_y=0.0,
        disp_vp=0.0,
    )
    return cfg, comparison


def build(cfg, closure, spatial, *, workers=1):
    """Keep the finite ky block and verify it forms exactly one open chain."""
    with jax.default_device(jax.devices("cpu")[0]):
        g = compute_geometry_from_config(cfg)
    if not np.isclose(g["krho"][1] * g["kthnorm"], cfg.grid.krhomax):
        raise ValueError("Reduced grid differs from the requested chain")
    g = {
        key: jax.device_put(x, jax.devices()[0]) if isinstance(x, jax.Array) else x
        for key, x in g.items()
    }
    g = quadrature(slice_ky_geometry(g, 1))
    op = Nodal(
        g,
        gkparams_from_config(cfg),
        closure=closure,
        spatial=spatial,
        constrain_origin=True,
        workers=workers,
    )
    if (
        len(op.chains) != 1
        or op.chains[0].grid.closed
        or op.chains[0].paths.shape != (1, cfg.grid.nkx)
    ):
        raise ValueError("Expected one open twist-and-shift chain at finite ky")
    return op, op.chains[0].paths[0]


def spectrum(x, axis):
    """Fold opposite Fourier bins without doubling the zero or Nyquist terms."""
    n = x.shape[axis]
    power = abs(np.fft.fft(x, axis=axis)) ** 2
    power = np.moveaxis(power, axis, 0).reshape(n, -1).sum(axis=1)
    j = np.arange(n)
    return np.bincount(np.minimum(j, n - j), weights=power)


def profiles(fields, cells, order):
    """Join the fields in link order with one copy of each shared face."""
    result = {}
    for key, field in zip(("phi", "apar", "bpar"), fields, strict=True):
        if field is None:
            continue
        turns = np.asarray(field)[..., 0].reshape(-1, len(order))[:, order].T
        if key == "apar":
            result[key] = np.r_[turns[:, :-1].ravel(), turns[-1, -1]]
        else:
            result[key] = turns[:, cells].ravel()
    return result


def noise(op, seed):
    rng = np.random.default_rng(seed)
    return op.project(
        tuple(
            (rng.normal(size=s) + 1j * rng.normal(size=s)) * t.fm
            for s, t in zip(op.shapes, op.grids, strict=True)
        )
    )


def even_fraction(x):
    return float(np.linalg.norm(x + x[::-1]) ** 2 / (4 * np.linalg.norm(x) ** 2))


def configure(parser, cases):
    parser.add_argument("case", choices=cases)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--closure", type=float, default=0.0, help="velocity damping strength")
    parser.add_argument("--spatial", type=float, default=0.0, help="spatial damping strength")
    parser.add_argument(
        "--grid", nargs=4, metavar=("NS", "TURNS", "NVPAR", "NMU"), type=int, required=True
    )
    parser.add_argument("--dt", type=float, help="optional upper bound on the automatic RK4 step")
    parser.add_argument("--steps", type=int, required=True, help="RK4 steps per window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="CPU workers for Landau tables")
    parser.add_argument(
        "--dry-run", action="store_true", help="Build and print the operator without advancing"
    )


def prepare(args, parser, *, adaptive):
    """Build the operator and report its physical inputs and actual device."""
    ns, nx, nv, nm = args.grid
    if ns < 8 or nx < 1 or nx % 2 != 1 or nv < 4 or nm < 2:
        parser.error("need NS >= 8, positive odd TURNS, NVPAR >= 4 and NMU >= 2")
    if not (
        (args.dt is None or 0 < args.dt < np.inf)
        and args.seed >= 0
        and min(args.steps, args.workers) > 0
    ):
        parser.error("need a positive timestep, step and worker counts, and nonnegative seed")
    if not all(0 <= x < np.inf for x in (args.closure, args.spatial)):
        parser.error("damping strengths must be finite and nonnegative")
    with jax.default_device(jax.devices("cpu")[0]):
        cfg, comparison = configuration(args.case, args.grid, getattr(args, "archive", None))
    cfg.solver.pop("dt", None)
    cfg.solver.update(n_steps=args.steps, adaptive_dt=adaptive)
    op, order = build(cfg, args.closure, args.spatial, workers=args.workers)
    limit = stability_limit(op)
    safety = op.p.fac_dtim_est
    if not 0 < safety <= 1:
        parser.error("need 0 < fac_dtim_est <= 1")
    ceiling = min(safety * limit, args.dt if args.dt is not None else np.inf)
    report = {
        **provenance(),
        "operator": "staggered",
        "parameters": vars(args).copy(),
        "timestep": {
            "method": "adaptive RK4" if adaptive else "fixed RK4",
            "modal_limit": limit,
            "safety": safety,
            "ceiling": ceiling,
        },
        "origin": "absent",
        "parallel": "open staggered",
        "shapes": op.shapes,
        "fields": ["phi"] + ["apar"] * op.p.nlapar + ["bpar"] * op.p.nlbpar,
        "collisions": "Landau" if op.p.collisions else "off",
        "coefficient_input": OmegaConf.to_container(cfg, resolve=True),
        "comparison": comparison,
        "ky": float(op.g["krho"][0]),
        "kx": np.asarray(op.g["kxrh"])[order].tolist(),
    }
    print(json.dumps(report, default=str), flush=True)
    return op, order, report
