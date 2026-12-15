"""Compare resolved and coarse kinetic stages on a common archive."""

import argparse
import itertools
import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.diagnostics.fluxes import get_integrals
from gyaradax.operators.poisson import calculate_phi
from gyaradax.operators.precompute import stage_coefficients
from verification.sbp_slab import evolve
from workflows.core import write_json
from workflows.sbp.archive import (
    CASES,
    grid,
    setup,
    source,
)
from workflows.sbp.metrics import (
    diagnostic,
    error,
    fit,
    fit_windows,
    heat,
    measures,
    potential_errors,
    project,
    relative,
    share,
    smooth_seed,
    smooth_state,
    tendency_terms,
)
from workflows.sbp.modes import branch, probe, replay, spectrum

TOLERANCES = np.array([0.05, 0.10, 0.05, 0.05])  # distribution, potential, ion and electron heat


def archive_share(phi):
    # Reproduce drive.py exactly, including its legacy real-space y size.
    s = np.moveaxis(phi, 0, 1)
    nx, _ns, ny = s.shape
    u = np.fft.irfftn(np.fft.ifftshift(s, axes=0), axes=(0, 2), s=(nx, ny), norm="forward")
    z = u.mean(2, keepdims=True)
    return [share(x, 1) for x in (z, u - z)]


def audit(case, out):
    path, ck = source(case)
    record = {"deck": str(path), "checkpoint": str(ck), "grids": {}}
    keys = [
        "vpgr",
        "mugr",
        "intvp",
        "intmu",
        "kxrh",
        "krho",
        "ixplus",
        "ixminus",
        "mas",
        "signz",
        "tmp",
        "de",
    ]
    for n in (18, 36, 72):
        g, p = grid(case, n, "native")
        coords = {k: np.asarray(g[k]) for k in keys}
        if n == 18:
            base = coords
        for k in keys:
            np.testing.assert_array_equal(coords[k], base[k])
        faces = sum(int((coords[k] < 0).sum()) for k in ("ixplus", "ixminus"))
        np.savez(out / f"{case}-{n}-grid.npz", **coords, sgrid=g["sgrid"], ints=g["ints"])
        record["grids"][n] = {
            "faces": faces,
            "matrix_GiB": faces * 768**2 * 8 / 2**30,
            "ds": p.sgr_dist,
        }
    g, p = grid(case, 18, "native")
    pre = stage_coefficients(g, p)
    with np.load(ck) as c:
        u = jnp.asarray(c["df"])
        assert u.shape == (2, 32, 12, 18, 191, 32) and u.dtype == jnp.complex128
        phi, flux = map(np.asarray, get_integrals(u, g, p, pre))
        t, step = float(c["time"]), int(c["step"])
        z, nz = archive_share(phi)
        record.update(
            time=t,
            step=step,
            heat=flux[:, 1].tolist(),
            archive_share=[z, nz],
            spectral_share=[share(phi[..., 0]), share(phi[..., 1:])],
            settings={
                k: getattr(p, k)
                for k in (
                    "disp_par",
                    "disp_vp",
                    "disp_x",
                    "disp_y",
                    "idisp",
                    "collisions",
                    "coll_pitch_angle",
                    "coll_en_scatter",
                    "coll_friction",
                    "nlapar",
                    "nlbpar",
                    "sbp_origin",
                )
            },
        )
        if case == "rv2":
            ref = c["fluxes"]
            record["phi_error"] = relative(phi, c["phi"])
        else:
            rows = [json.loads(line) for line in (ck.parent / "nyq.jsonl").read_text().splitlines()]
            row = next(r for r in rows if r["step"] == step and abs(r["t"] - t) < 1e-7)
            ref = np.array(row["flux"])
            record["share_error"] = max(abs(z - row["zonal_nyq"]), abs(nz - row["nonzonal_nyq"]))
            record["rms_error"] = float(abs(np.mean(abs(phi) ** 2) ** 0.5 / row["phi_rms"] - 1))
        record["flux_error"] = relative(flux, ref)
        record["heat_error"] = abs(flux[:, 1] / ref[:, 1] - 1).tolist()
    write_json(out / f"{case}-audit.json", record)
    if (
        max(record[k] for k in record if k.endswith("_error") and k != "heat_error") > 1e-8
        or max(record["heat_error"]) > 1e-8
    ):
        raise ValueError(f"{case} failed checkpoint reproduction")


def compare(case, args, kind, ky):
    from gyaradax.operators.poisson import even_moment
    from gyaradax.operators.sbp_parallel import _project

    scheme = args.scheme
    name = f"{case}-{scheme}-{kind}"
    start = time.monotonic()
    coarse = setup(case, 18, scheme, ky)
    g, p, pre = coarse

    def norm(x):
        return np.sqrt(np.asarray(measures(x, *coarse)))

    def delta(a, b):
        return norm(a - b) / norm(b)

    # Specify smooth initial h, so the charge response is solved consistently.
    def initial(block):
        geometry, _, coeff = block
        h = probe(geometry, coeff, kind)
        return h - coeff.sbp.maxwell * _project(even_moment(h, coeff), coeff)

    x = initial(coarse)

    def run(u, block, factor=1):
        steps = round(args.window / 0.00025) * factor * (u.shape[-3] // 18)
        return evolve(u, *block, args.window / steps, steps)

    references = {}
    fits = {}
    rec = {"window": args.window}
    low, high = args.ns[1:]
    starts = {}
    for n in (low, high):
        fine = setup(case, n, scheme, ky)
        u = initial(fine)
        y = project(u, 18, g)
        starts[n] = y
        terms = tendency_terms(u, y, fine, coarse).sum(axis=0)
        fits[n] = fit(terms)
        z = project(run(u, fine), 18, g)
        end = run(u, fine, 2)
        half = project(end, 18, g)
        direct = project(calculate_phi(fine[0], end, params=fine[1], pre=fine[2]), 18, g)
        solved = calculate_phi(g, half, params=p, pre=pre)
        del end
        references[n] = half
        rec[str(n)] = {
            "fit": fits[n],
            "phi_projection_discrepancy": relative(np.asarray(solved), np.asarray(direct)),
            "gram": terms.tolist(),
            "initial": delta(y, x).tolist(),
            "time_error": delta(z, half).tolist(),
            "response": (norm(half) / norm(x)).tolist(),
        }
        print(name, n, rec[str(n)], time.monotonic() - start)
        del fine, u
    rec.update(grids=args.ns, restricted_start=args.restricted_start)
    ref = references[high]
    uncertainty = delta(references[low], ref) + sum(
        np.array(rec[str(n)]["time_error"]) for n in (low, high)
    )
    if args.restricted_start:
        x = starts[high]
        rec["start_difference"] = delta(starts[low], x).tolist()
        uncertainty += np.array(rec["start_difference"])
    rec["uncertainty"] = uncertainty.tolist()
    tol = TOLERANCES[:2]
    rec["resolved"] = bool(np.all(uncertainty < tol))
    scan = []
    candidates = {0.0, 0.001, 0.01, 0.1, 1.0}
    candidates.update(r["d"] for r in fits.values() if r["d"] is not None and r["d"] <= 1)

    def evaluate(d):
        block = (g, replace(p, disp_par=d), pre)
        a = run(x, block)
        half = run(x, block, 2)
        err = delta(half, ref)
        temporal = delta(a, half)
        phi = calculate_phi(g, half, params=p, pre=pre)
        target = calculate_phi(g, ref, params=p, pre=pre)
        overlap = complex(
            jnp.vdot(target, phi) / jnp.sqrt(jnp.vdot(target, target) * jnp.vdot(phi, phi))
        )
        scan.append(
            {
                "d": d,
                "error": err.tolist(),
                "phi_overlap": [overlap.real, overlap.imag],
                "amplitude_ratio": (norm(half) / norm(ref)).tolist(),
                "time_error": temporal.tolist(),
                "passes": bool(np.all(err + temporal + uncertainty <= tol)),
            }
        )
        return scan[-1]

    initial_scan = [evaluate(d) for d in sorted(candidates)]
    for left, right in itertools.pairwise(initial_scan):
        if left["passes"] == right["passes"]:
            continue
        for _ in range(8):
            test = evaluate((left["d"] + right["d"]) / 2)
            if test["passes"] == left["passes"]:
                left = test
            else:
                right = test
    rec["scan"] = sorted(scan, key=lambda item: item["d"])
    rec["seconds"] = time.monotonic() - start
    write_json(args.out / (name + ".json"), rec)


def nonlinear(case, args):
    start = time.monotonic()
    scheme = args.scheme
    name = f"{case}-{scheme}-nl" + ("-smooth" if args.smooth_start else "")
    coarse = setup(case, 18, scheme, None)
    g, p, pre = coarse
    with np.load(source(case)[1]) as c:
        x = jnp.asarray(c["df"])
    x = x.at[..., int(g["ixzero"]), 0].set(0)
    if args.smooth_start:
        seed = smooth_seed(x, g["sgrid"])
        x = smooth_state(seed, g["sgrid"])
    record = {"window": args.window, "initial": diagnostic(x, coarse), "grids": args.ns}
    record["smooth_start"] = args.smooth_start
    print("initial", record)
    refs = {}
    for n in args.ns[1:]:
        fine = setup(case, n, scheme, None)
        u = smooth_state(seed, fine[0]["sgrid"]) if args.smooth_start else project(x, n, g)
        steps = round(args.window / 0.00025) * n // 18
        dt = args.window / steps
        # First window from the transferred archive, second at a later time.
        rows = []
        for i in range(args.windows):
            y = project(u, 18, g)
            row = {
                "start": diagnostic(y, coarse),
                "transfer": error(y, x, coarse) if i == 0 else None,
            }
            by_ky = tendency_terms(u, y, fine, coarse)
            terms = by_ky.sum(axis=0)
            row.update(gram=terms.tolist(), fit=fit(terms))
            row.update(zonal_fit=fit(by_ky[0]), nonzonal_fit=fit(by_ky[1:].sum(axis=0)))
            print(name, n, i, "tendency", row, time.monotonic() - start)
            v = evolve(u, *fine, dt, steps)
            # Finish the projection before allocating a second full RK workspace.
            ref = project(v, 18, g).block_until_ready()
            del v
            u = evolve(u, *fine, dt / 2, steps * 2)
            half = project(u, 18, g).block_until_ready()
            row.update(time_error=error(ref, half, coarse), end=diagnostic(half, coarse))
            if n == args.ns[1]:
                refs[i] = half
            elif i in refs:
                row["fine_error"] = error(refs[i], half, coarse)
                row["fine_phi_by_sector"] = potential_errors(refs[i], half, coarse)
            candidates = {0.0, 0.01, 0.1, 1.0}
            d = row["fit"]["d"]
            if d is not None and 0 < d <= 1:
                candidates.add(d)
            row["scan"] = []
            for d in sorted(candidates):
                block = g, replace(p, disp_par=d), pre
                k = round(args.window / 0.00025)
                z = evolve(y, *block, args.window / k, k)
                zh = evolve(y, *block, args.window / (2 * k), 2 * k)
                row["scan"].append(
                    {
                        "d": d,
                        "error": error(zh, half, coarse),
                        "phi_by_sector": potential_errors(zh, half, coarse),
                        "time_error": error(z, zh, coarse),
                        "heat": np.asarray(heat(zh, *block)).tolist(),
                    }
                )
                del z, zh
            if "fine_error" in row:
                uncertainty = (
                    np.asarray(row["fine_error"])
                    + row["time_error"]
                    + np.asarray(record[str(args.ns[1])][i]["time_error"])
                )
                tol = TOLERANCES
                row["uncertainty"] = uncertainty.tolist()
                row["resolved"] = bool(np.all(uncertainty < tol))
                for candidate in row["scan"]:
                    candidate["passes"] = bool(
                        np.all(uncertainty + candidate["error"] + candidate["time_error"] <= tol)
                    )
            rows.append(row)
            record[str(n)] = rows
            record.setdefault("relative_fit", {})[str(n)] = fit_windows(rows)
            record["seconds"] = time.monotonic() - start
            stats = jax.devices()[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                record["peak_GiB"] = stats["peak_bytes_in_use"] / 2**30
            write_json(args.out / (name + ".json"), record)
            del y, ref, half
        del u, fine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("audit", "spectrum", "compare", "branch", "nonlinear", "replay")
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--scheme", choices=("native", "sbp_4_2_linked"), default="sbp_4_2_linked")
    parser.add_argument("--ns", type=int, nargs="+", default=[18, 36, 72])
    parser.add_argument("--ky", type=int, default=1)
    parser.add_argument("--d", type=float, default=0.0)
    parser.add_argument("--interval", type=float, default=0.4)
    parser.add_argument("--ncv", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=0)
    parser.add_argument("--window", type=float, default=0.032)
    parser.add_argument(
        "--probes",
        nargs="+",
        choices=("packet", "smooth", "zonal"),
        default=["packet", "smooth", "zonal"],
    )
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--restricted-start", action="store_true")
    parser.add_argument("--smooth-start", action="store_true")
    args = parser.parse_args()
    if args.smooth_start and args.action != "nonlinear":
        parser.error("--smooth-start requires nonlinear evolution")
    if args.action in ("branch", "spectrum") and not args.case:
        args.case = "534"
    if args.action in ("compare", "nonlinear") and (
        len(args.ns) != 3
        or args.ns[0] != 18
        or not 18 < args.ns[1] < args.ns[2]
        or any(n % 18 for n in args.ns)
        or args.window < 0.00025
        or args.windows < 1
    ):
        parser.error(
            "Use 18 and two increasing multiples of 18, window >= 0.00025 and windows >= 1"
        )
    if args.scheme == "native" and args.action not in ("audit", "spectrum"):
        parser.error("Select an SBP closure for refinement")
    if (
        args.scheme == "native"
        and args.action == "spectrum"
        and (args.case != "534" or args.ns != [18])
    ):
        parser.error("The native validation requires --case 534 --ns 18")
    args.out.mkdir(parents=True, exist_ok=True)
    print(jax.devices(), jax.__version__)
    if args.action == "replay":
        if args.case not in ("534", None):
            parser.error("Replay requires the 534 native eigenpair")
        return replay(args.out)
    for case in [args.case] if args.case else CASES:
        if args.action == "audit":
            audit(case, args.out)
        elif args.action == "spectrum":
            spectrum(case, args)
        elif args.action == "compare":
            for kind in args.probes:
                compare(case, args, kind, {"packet": 1, "smooth": 13, "zonal": 0}[kind])
        elif args.action == "nonlinear":
            nonlinear(case, args)
        elif args.action == "branch":
            branch(case, args)


if __name__ == "__main__":
    main()
