"""Verification drivers for staggered SBP, separate from the production closure registry."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.core.jax_config import enable_x64
from gyaradax.diagnostics.telemetry import _git_revision
from verification import cases, orbit_run, sbp_slab, wave_run
from verification import checkerboard as cb
from verification import kinetic_checkerboard as kc
from verification import orbit_theory as ot

from .checkerboards import checker
from .evolution import integrate
from .grid import quadrature
from .identities import identities


def regression(c, refine, steps, velocity_damping):
    opts = dict(c.options)
    nsub = opts.pop("substeps") or 2
    nsub *= refine * steps
    opts.update(strength=0.0, damping="curvature")
    audit = None
    evolve = partial(integrate, velocity_damping=velocity_damping)
    if c.model in ot.CASES:
        opts["axis_correction"] = True
        per = opts.pop("samples_per_block", None)
        opts.pop("closure", None)
        m = orbit_run.configuration(c.model, **opts)
        opts["ns"] = m["ns"] * refine
        if "blocks" in m:
            audit = []
        data = orbit_run.run(
            c.model,
            **opts,
            substeps=nsub,
            samples_per_block=per,
            integrator=partial(evolve, audit=audit),
        )
    else:
        opts["ns"] *= refine
        data = wave_run.run_wave(
            SimpleNamespace(**opts), substeps=nsub, integrator=evolve, axis_correction=True
        )
    m = data["meta"]
    for entry in [m, *m.get("scan", [])]:
        # names a damping form of the production closure
        entry.pop("sbp_damping", None)
        entry.update(
            parallel_closure="staggered",
            spatial_damping=0.0,
            velocity_damping=velocity_damping,
            substeps=nsub,
        )
    if audit is not None:
        m["scoring_norm"] = "sbp_4_2_linked"
    result = cases.evaluate(c, data)
    if audit is not None:
        result["staggered_budget"] = audit
    return result


def recurrence(n, steps, velocity_damping):
    from gyaradax.operators.precompute import stage_coefficients

    g, p = sbp_slab.slab(n, kx=1.0, mass_ratio=1.0, sidebands=10)
    g, p = quadrature(g), replace(p, drive_scale=1.0)
    pre = stage_coefficients(g, p)
    x, period, exact = sbp_slab.recurrence_launch(g, p, pre)

    def observe(u):
        return u[:, 0, 0, :, :, 1]

    args = jnp.asarray(x), g, p, pre, period, 2, 1.0, observe, 128 * steps
    _, trace, dt = integrate(*args, velocity_damping=velocity_damping)
    half, end = trace[1:, 0]

    def power(y):
        return np.mean(np.sum(abs(y) ** 2, axis=-1))

    vals = {
        "half_error": np.sqrt(power(half - exact(period / 2))),
        "half_carrier": np.mean(abs(half[:, 10]) ** 2),
        "returned": np.mean(abs(end[:, 10]) ** 2),
        "loss": 1 - power(end),
        "error": np.sqrt(power(end - trace[0, 0])),
        "species": np.max(abs(trace[:, 0] - trace[:, 1])),
    }
    checks = {
        k: abs(vals[k]) < v
        for k, v in {
            "half_error": 0.005,
            "half_carrier": 1e-6,
            "loss": 1e-8,
            "error": 0.004,
            "species": 1e-11,
        }.items()
    }
    checks["returned"] = vals["returned"] > 0.9999
    return {"ns": n, "values": vals, "checks": checks, "dt": dt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="+",
        help="identities, slab, CB1, CB6 to CB9, recurrence, or registered orbit and wave cases",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--ns",
        type=int,
        action="append",
        help="cells per turn (default 16), repeat in increasing order for refinement",
    )
    parser.add_argument("--mass", type=float, default=0.0002724486)
    parser.add_argument(
        "--k", type=float, default=0.05, help="CB6 and CB9 perpendicular wavenumber"
    )
    kc.velocity_options(parser)
    parser.add_argument(
        "--refine", type=int, default=1, help="registered orbit and wave cases only"
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--shear", type=float, default=0.4, help="magnetic shear for identities")
    parser.add_argument(
        "--collisions", action="store_true", help="include the full Landau form in identities"
    )
    parser.add_argument("--vcor", type=float, default=0.0, help="rotation for identities")
    parser.add_argument(
        "--velocity-damping",
        type=float,
        default=0.0,
        help="numerical velocity loss outside identities, 1 balances the phase winding",
    )
    args = parser.parse_args()
    grids = args.ns or [16]
    for parity in (0, 1):
        sizes = [n for n in grids if n % 2 == parity]
        if sizes != sorted(set(sizes)):
            parser.error("Increase --ns within each parity")
    if "CB1" in args.names and all(n % 2 for n in grids):
        parser.error("CB1 needs an even --ns")
    if (
        min(grids) < 8
        or not np.isfinite([args.k, args.mass, args.shear, args.vcor]).all()
        or args.refine < 1
        or args.steps < 1
        or args.mass <= 0
        or args.k <= 0
        or not 0 <= args.velocity_damping < np.inf
    ):
        parser.error(
            "Expected ns>=8, finite inputs, positive refinement factors, mass and perpendicular wavenumber, nonnegative damping"
        )
    enable_x64()
    device = jax.devices()[0].device_kind
    print(
        device,
        "jax",
        jax.__version__,
        "staggered fp64, closed Fourier and open SBP",
        args,
        flush=True,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    registered = {case.name: case for case in cases.regressions()}
    from workflows import waves

    for path, options, count in waves.plan():
        label, config = path.split("/")
        if config == "s24-upwind0":
            key = "wave-" + label
            registered[key] = waves.point(key, options, 2 * count)
    probes = {"identities", "recurrence", "slab", "CB1", "CB6", "CB7", "CB8", "CB9"}
    unknown = set(args.names) - probes - registered.keys()
    if unknown:
        parser.error(f"Unknown experiments {sorted(unknown)}")
    revision = _git_revision()
    failed = False
    previous = {}
    jobs = [(name, n) for name in args.names for n in ([None] if name in registered else grids)]
    for name, n in jobs:
        print("start", name, n, flush=True)
        if name == "CB1" and n % 2:
            print("skip CB1 requires an even grid", flush=True)
            continue
        label = name if name in registered else f"{name}-{n}"
        k = kc.CB7_K if name == "CB7" else args.k
        try:
            if name in registered:
                result = regression(
                    registered[name], args.refine, args.steps, args.velocity_damping
                )
            elif name == "identities":
                result = identities(n, args.mass, args.shear, args.collisions, args.vcor)
            elif name == "recurrence":
                result = recurrence(n, args.steps, args.velocity_damping)
            else:
                result = checker(
                    n,
                    args.mass,
                    k,
                    [name],
                    args.steps,
                    args.nvpar,
                    args.nmu,
                    velocity_damping=args.velocity_damping,
                )
            json.dumps(result, default=lambda x: x.tolist(), allow_nan=False)
        except (AssertionError, FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
            result = {
                "status": "unresolved",
                "reason": str(exc) or type(exc).__name__,
                "checks": {"resolved": False},
            }
            if name in ("slab", "CB1", "CB6", "CB7", "CB8", "CB9"):
                result.update(ns=n, kinetic={"me": args.mass, "k": k}, rows=[])
        if name == "CB7":
            result["kinetic"].update(nvpar=args.nvpar, nmu=args.nmu)
        if name in ("slab", "CB7"):
            key = name, n % 2
            coarse = previous.get(key)
            previous[key] = result.copy()
            if coarse is not None:
                checks = (
                    cb.refinement(coarse, result)
                    if coarse["rows"] and result["rows"]
                    else {"resolved pair": False}
                )
                result["refinement"] = {"from_ns": coarse["ns"], "checks": checks}
                print("refinement", coarse["ns"], n, checks, flush=True)
                if not all(checks.values()):
                    result.setdefault("status", "fail")
        if "status" not in result:
            result["status"] = "pass" if all(result["checks"].values()) else "fail"
        failed |= result["status"] not in ("pass", "diagnostic")
        result.update(
            device=device,
            jax=jax.__version__,
            operator="staggered",
            revision=revision,
            precision="fp64",
        )
        if name != "identities":
            evolved = name in registered or name in ("CB1", "CB7", "recurrence")
            result.update(
                spatial_damping=0.0, velocity_damping=args.velocity_damping if evolved else 0.0
            )
        if name in registered:
            result["refine"] = args.refine
        if name in registered or name in ("slab", "CB1", "recurrence"):
            result["steps"] = args.steps
        (args.out / (label + ".json")).write_text(
            json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2)
        )
        print("done", label, result["status"], result["checks"], flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
