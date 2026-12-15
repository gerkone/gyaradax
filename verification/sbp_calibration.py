"""Reproduce the kinetic SBP refinement experiment using the UKAEA archive."""

import argparse
import itertools
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gyaradax.core.config import ParallelClosure
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_config, load_config
from gyaradax.diagnostics.fluxes import get_integrals
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.poisson import calculate_phi, charge_density
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.solver.krylov import slice_ky_geometry
from verification.sbp_slab import evolve

TOLERANCES = np.array([0.05, 0.10, 0.05, 0.05])  # distribution, potential, ion and electron heat
CASES = {"534": "k534_d1", "749": "k749_d4", "rv2": "rv2_000"}


def data_directory(variable):
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable} to the directory containing the requested data")
    return Path(value).expanduser()


def study_directory():
    return data_directory("GYARADAX_UKAEA_ROOT") / "kinetic_rv1_datagen/studies/s_banding"


def source(case):
    if case == "rv2":
        archive = data_directory("GYARADAX_UKAEA_ROOT") / "preprocessed_v2/kinetic/archive/kv2_00000"
        return archive / "config.yaml", archive / "checkpoint/step_261516.npz"
    name = CASES[case]
    study = study_directory()
    return study / f"configs/eval/{name}.yaml", study / f"runs_eval/{name}/ckpt.npz"


def grid(case, n, scheme, ky=None):
    cfg = load_config(str(source(case)[0]))
    cfg.grid.ns = n
    cfg.geometry.sgr_dist = 1 / n
    p = gkparams_from_config(
        cfg,
        backend="jax",
        parallel_closure=scheme,
        mixed_precision=False,
        fused_linear=False,
        fused_bracket=False,
        linear_arith="fp64",
        non_linear=ky is None,
        adaptive_dt=False,
    )
    assert not (p.nlapar or p.nlbpar or p.adiabatic_electrons)
    if scheme != "native":
        p = replace(p, disp_par=0.0)
    g = species_geometry(compute_geometry_from_config(cfg), p)
    np.testing.assert_allclose(g["sgrid"], (np.arange(n) + 0.5) / n - 0.5, atol=1e-14)
    np.testing.assert_allclose(g["kxrh"], np.arange(-95, 96) * g["kxrh"][96], atol=1e-14)
    if ky is not None:
        g = slice_ky_geometry(g, ky)
        assert bool(g["krho"][0] == 0) == (ky == 0)
    return g, p


def archive_share(phi):
    # Reproduce drive.py exactly, including its legacy real-space y size.
    s = np.moveaxis(phi, 0, 1)
    nx, _ns, ny = s.shape
    u = np.fft.irfftn(np.fft.ifftshift(s, axes=0), axes=(0, 2), s=(nx, ny), norm="forward")
    z = u.mean(2, keepdims=True)
    return [share(x, 1) for x in (z, u - z)]


def share(x, axis=0):
    a = np.moveaxis(np.asarray(x), axis, 0)
    alt = a[::2].sum(0) - a[1::2].sum(0)
    return float(np.sum(abs(alt) ** 2) / max(len(a) * np.sum(abs(a) ** 2), 1e-300))


def relative(x, y):
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))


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
    save(out / f"{case}-audit.json", record)
    if (
        max(record[k] for k in record if k.endswith("_error") and k != "heat_error") > 1e-8
        or max(record["heat_error"]) > 1e-8
    ):
        raise ValueError(f"{case} failed checkpoint reproduction")


def save(path, data):
    text = json.dumps(data, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n")
    tmp.replace(path)
    print("saved", path, flush=True)


def archived(ky):
    stem = study_directory() / "runs_lin/cause534_ns18_d1"
    df = np.load(str(stem) + "_df.npy", mmap_mode="r")
    return jnp.asarray(df[..., ky : ky + 1], dtype=jnp.complex128)


def probe(g, pre, kind):
    s = g["sgrid"][:, None, None]
    x = jnp.arange(len(g["kxrh"]))[:, None] - int(g["ixzero"])
    if kind == "zonal":
        profile = (abs(x) == 1) * jnp.cos(2 * jnp.pi * s)
    else:
        turns = {"packet": 7, "smooth": 1, "cutoff": len(s) / 2}[kind]
        profile = (x == 0) * jnp.cos(jnp.pi * s) ** 4 * jnp.exp(2j * jnp.pi * turns * s)
    return (
        pre.species.fmaxwl * profile * jnp.array([1.0, -1.0])[:, None, None, None, None, None]
    ).astype(jnp.complex128)


@jax.jit
def rhs(u, g, p, pre):
    ops = create_ops(pre, p)
    r, phi, _, _ = ops.linear_stage(u, g, p)
    if p.non_linear:
        r += ops.nonlinear_term_iii(u, phi, g)
    return r


def rate(u, g, p, pre):
    r = rhs(u, g, p, pre)
    phi = calculate_phi(g, u, params=p, pre=pre)
    electron = charge_density(g, u)[1]
    dr = calculate_phi(g, r, params=p, pre=pre)
    lam = complex(jnp.vdot(u, r) / jnp.vdot(u, u))
    lp = complex(jnp.vdot(phi, dr) / jnp.vdot(phi, phi))
    return {
        "gamma": lam.real,
        "imag": lam.imag,
        "phi_gamma": lp.real,
        "phi_imag": lp.imag,
        "residual": float(jnp.linalg.norm(r - lam * u) / jnp.linalg.norm(u)),
        "phi_residual": float(jnp.linalg.norm(dr - lp * phi) / jnp.linalg.norm(phi)),
        "nyquist": share(phi),
        "electron_charge_nyquist": share(electron),
        "amp": float(jnp.linalg.norm(phi)),
    }


def spectrum(case, args):
    from gyaradax.solver.cfl import linear_stability_limit
    from gyaradax.solver.eigenvalue import eigensolve_linear_jax

    ky = args.ky
    for n in args.ns:
        start = time.monotonic()
        g, p = grid(case, n, args.scheme, ky)
        if args.scheme != "native":
            p = replace(p, disp_par=args.d)
        pre = stage_coefficients(g, p)
        cap = float(linear_stability_limit(g, p, pre))
        print("setup", n, ky, "dt cap", cap, time.monotonic() - start, flush=True)
        name = f"{case}-{args.scheme}-{n}-ky{ky}-d{p.disp_par:g}"
        if args.scheme == "native":
            assert n == 18 and case == "534"
            u = archived(ky)
            phi = calculate_phi(g, u, params=p, pre=pre)
            ref = np.load(study_directory() / "runs_lin/cause534_ns18_d1_phi.npy")[..., ky : ky + 1]
            print("native phi mismatch", relative(np.asarray(phi), ref))
        else:
            u = probe(g, pre, "cutoff") + probe(g, pre, "smooth")
        rec = {
            "cap": cap,
            "initial": rate(u, g, p, pre),
            "ncv": args.ncv,
            "interval": args.interval,
            "restarts": args.restarts,
        }
        print(rec, flush=True)
        dt = 0.8 * cap
        if args.scheme == "native":
            elapsed = 0
            for t in (1, 4, 8):
                elapsed += t
                steps = int(np.ceil(t / dt))
                u = evolve(u, g, p, pre, t / steps, steps)
                rec[f"after_{elapsed}"] = rate(u, g, p, pre)
                print(elapsed, rec[f"after_{elapsed}"], time.monotonic() - start)
        if args.ncv:
            vals, vecs, res = eigensolve_linear_jax(
                g,
                p,
                pre=pre,
                k=3,
                ncv=args.ncv,
                n_steps_per_matvec=int(np.ceil(args.interval / dt)),
                dt=dt,
                v0=u,
                max_restarts=args.restarts,
                return_residuals=True,
            )
            rec["ritz"] = [rate(jnp.asarray(v), g, p, pre) for v in vecs]
            rec["relative_residual"] = res.tolist()
            rec["credible"] = (res < 1e-4).tolist()
            np.savez(args.out / (name + "-ritz.npz"), vecs=vecs, vals=vals)
        rec["seconds"] = time.monotonic() - start
        save(args.out / (name + ".json"), rec)


def transfer_matrix(src, dst):
    """Fit the common Fourier space on a block and its two linked neighbours.

    Retain the sine quadrature at the coarse Nyquist frequency (cell centres).
    Use the source SBP quadrature for least squares. Only the middle block
    is evaluated, avoiding a periodic identification of individual kx blocks.
    """
    from gyaradax.operators.sbp_parallel import block_weights

    edge = 3 * min(src, dst) // 2

    def basis(n):
        theta = 2 * np.pi * (np.arange(3 * n) + 0.5)[:, None] / (3 * n)
        return np.hstack([np.cos(theta * np.arange(edge)), np.sin(theta * np.arange(1, edge + 1))])

    f = basis(src)
    w = np.tile(block_weights(ParallelClosure.SBP_4_2_LINKED, src), 3)
    return basis(dst)[dst : 2 * dst] @ np.linalg.solve((f.T * w) @ f, f.T * w)


@jax.jit
def transfer(u, matrix, minus, plus):
    # Reflect at a true open end to avoid identifying the two ends of a chain.
    def neighbour(link, edge):
        other = u[..., jnp.maximum(link, 0), jnp.arange(link.shape[1])]
        return jnp.where(link >= 0, other, edge)

    a, b, c = jnp.split(matrix, 3, axis=1)

    def apply(m, x):
        return jnp.einsum("ij,...jxy->...ixy", m, x)

    edge = u[..., ::-1, :, :]
    return apply(a, neighbour(minus, edge)) + apply(b, u) + apply(c, neighbour(plus, edge))


def project(u, dst, g):
    if u.shape[-3] == dst:
        return u
    m = transfer_matrix(u.shape[-3], dst)
    return transfer(u, jnp.asarray(m), g["ixminus"], g["ixplus"])


def dual(u, g, p, pre):
    sbp = pre.sbp
    phi = calculate_phi(g, u, params=p, pre=pre)
    h = u + sbp.maxwell * pre.species.bessel * phi
    return sbp.mass * sbp.norm * g["parseval"] * h, phi


@jax.jit
def measures(u, g, p, pre):
    h, phi = dual(u, g, p, pre)
    return jnp.stack(
        [jnp.vdot(h, u).real, jnp.sum(abs(phi) ** 2 * pre.sbp.norm * g["parseval"])]
    )


@jax.jit
def gram_by_ky(b, e, g, p, pre):
    hb, _ = dual(b, g, p, pre)
    he, _ = dual(e, g, p, pre)

    def inner(x, y):
        return (x.conj() * y).real.sum(axis=tuple(range(x.ndim - 1)))

    return jnp.stack([inner(hb, b), inner(hb, e), inner(he, e)], axis=1)


def fit(terms):
    bb, be, ee = map(float, terms)
    if min(bb, ee) <= 1e-28:
        return {"d": None, "remaining": None}
    d = max(0.0, be / bb)
    return {
        "d": d,
        "remaining": float(np.sqrt(max(0.0, 1 - d * be / ee))),
        "cosine": be / np.sqrt(bb * ee),
    }


def tendency_terms(u, y, fine, coarse):
    """Gram entries for the exact filter direction and missing coarse tendency."""
    g, p, pre = coarse
    r = rhs(y, *coarse)
    b = rhs(y, g, replace(p, disp_par=1.0), pre) - r
    e = project(rhs(u, *fine), y.shape[-3], g) - r
    return np.asarray(gram_by_ky(b, e, *coarse))


def fit_windows(rows):
    """Give each nonzero discrepancy equal weight in the relative squared error."""
    grams = np.array([row["gram"] for row in rows])
    sample = grams[grams[:, 2] > 1e-28]
    if not len(sample):
        return fit((0, 0, 0))
    return fit(np.mean(sample / sample[:, 2, None], axis=0))


def setup(case, n, scheme, ky):
    start = time.monotonic()
    g, p = grid(case, n, scheme, ky)
    if ky is not None:
        g, _ = central_chain(g)
    pre = stage_coefficients(g, p)
    sbp = pre.sbp
    size = sum(
        table.nbytes
        for table in (sbp.mu_basis, sbp.face_correction, sbp.face_even_odd)
        if table is not None
    )
    print(
        "grid", case, n, ky, scheme, "face MiB", size / 2**20, "seconds", time.monotonic() - start
    )
    return g, p, pre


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
    save(args.out / (name + ".json"), rec)


@jax.jit
def work(u, g, p, pre):
    from gyaradax.operators.collisions import collision_term
    from gyaradax.operators.sbp_parallel import (
        _neighbours,
        _upwind_rate,
        sbp_moments,
        sbp_parallel_rhs,
    )

    h, phi = dual(u, g, p, pre)
    sbp = pre.sbp

    def power(f):
        return jnp.vdot(h, jnp.where(sbp.active, f, 0)).real

    face = power(sbp_parallel_rhs(u, phi, None, replace(p, disp_par=0.0), pre, sbp_moments(u, pre)))
    coll = power(collision_term(u, p, pre.collisions)) if p.collisions else jnp.array(0.0)
    if p.sbp_damping == "upwind":
        x = sbp.amplitude * (u + sbp.maxwell * pre.species.bessel * phi)
        filt = power(_upwind_rate(x, sbp))
    else:
        _, left, right, _ = _neighbours(u, sbp)
        delta = left - 2 * u + right
        delta = delta.at[..., 0, :, :].multiply(sbp.minus >= 0)
        delta = delta.at[..., -1, :, :].multiply(sbp.plus >= 0)
        filt = (
            -jnp.sum(
                sbp.mass * pre.species.abs_dum2_par * g["parseval"] * abs(delta) ** 2
            )
            / 12
        )
    return {
        "face": face,
        "collisions": coll,
        "unit_filter": filt,
        "energy": 0.5 * jnp.vdot(h, u).real,
    }


@jax.jit
def heat(u, g, p, pre):
    return get_integrals(u, g, p, pre)[1][:, 1]


def energy_coordinates(u, g, p, pre):
    """Kinetic and field coordinates whose squared norms sum to twice W."""
    sbp = pre.sbp
    phi = calculate_phi(g, u, params=p, pre=pre)
    weight = sbp.norm * g["parseval"]
    field = -pre.fields.phi_diag / (g["bn"] * abs(g["ffun"]))[:, None, None]

    return (
        jnp.sqrt(weight * sbp.mass) * u,
        jnp.sqrt(weight * jnp.where(sbp.active, field, 0)) * phi,
    )


@jax.jit
def spectrum_energy(u, g, p, pre):
    """Parseval partition of W within each block after quadrature weighting.

    The block Fourier index measures banding, not a global eigenmode on an open chain.
    Both positive contributions sum to the same kinetic electrostatic SBP energy.
    """
    kinetic, field = energy_coordinates(u, g, p, pre)

    def power(x):
        return abs(jnp.fft.fft(x, axis=-3, norm="ortho")) ** 2 / 2

    energy = power(kinetic).sum((0, 1, 2)) + power(field)
    by_ky = energy.sum(axis=1)
    return jnp.stack([by_ky[:, 0], by_ky[:, 1:].sum(axis=1)])


def diagnostic(u, block):
    g, p, pre = block
    phi = np.asarray(calculate_phi(g, u, params=p, pre=pre))
    result = {k: float(v) for k, v in work(u, *block).items()}
    bands = np.asarray(spectrum_energy(u, *block))
    np.testing.assert_allclose(bands.sum(), result["energy"], rtol=3e-11)
    result["block_energy"] = bands.tolist()
    result.update(
        heat=np.asarray(heat(u, *block)).tolist(), nyquist=[share(phi[..., 0]), share(phi[..., 1:])]
    )
    return result


def error(u, ref, block):
    du = np.sqrt(np.asarray(measures(u - ref, *block)) / np.asarray(measures(ref, *block)))
    dq = np.abs(np.asarray(heat(u, *block)) / np.asarray(heat(ref, *block)) - 1)
    return np.r_[du, dq].tolist()


def smooth_seed(x, s):
    """Project each velocity and Fourier component onto a smooth block envelope."""
    weight = jnp.cos(jnp.pi * s[:, None, None]) ** 4
    return jnp.sum(x * weight, axis=-3, keepdims=True) / jnp.sum(weight**2)


def smooth_state(seed, s):
    # The envelope and its first three derivatives vanish at both ends.
    return seed * jnp.cos(jnp.pi * s[:, None, None]) ** 4


def potential_errors(u, ref, block):
    g, p, pre = block
    phi = calculate_phi(g, u, params=p, pre=pre)
    target = calculate_phi(g, ref, params=p, pre=pre)
    weight = pre.sbp.norm * g["parseval"]

    def power(x):
        by_ky = jnp.sum(weight * abs(x) ** 2, axis=(0, 1))
        return jnp.stack([by_ky[0], by_ky[1:].sum()])

    return np.sqrt(np.asarray(power(phi - target)) / np.asarray(power(target))).tolist()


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
            save(args.out / (name + ".json"), record)
            del y, ref, half
        del u, fine


def central_chain(g):
    """Take the complete excited chain or the zonal pair and frozen origin."""
    labels = np.asarray(g["mode_label"])[:, 0]
    center = int(g["ixzero"])
    if float(g["krho"][0]) == 0:
        ix = np.arange(center - 1, center + 2)
    else:
        ix = np.flatnonzero(labels == labels[center])
    loc = np.full(len(labels) + 1, -1, dtype=np.int32)
    loc[ix] = np.arange(len(ix))
    block = {
        **g,
        "kxrh": g["kxrh"][ix],
        "ixzero": int(np.where(ix == g["ixzero"])[0][0]),
        "mode_label": g["mode_label"][ix],
    }
    for key in ("ixplus", "ixminus"):
        link = np.asarray(g[key])[ix]
        assert np.all((link < 0) | (loc[link] >= 0))
        block[key] = jnp.asarray(loc[link])
    # The SBP operator reads the reciprocal links directly.
    for key in ("pos_par_grid_class", "kx_shift", "s_shift", "valid_shift"):
        block.pop(key, None)
    return block, ix


def branch(case, args):
    from gyaradax.solver.cfl import linear_stability_limit

    ky = args.ky
    assert args.scheme != "native" and ky > 0 and case == "534"
    name = f"{case}-{args.scheme}-branch{ky}-d{args.d:g}"
    v = None
    summary = {}
    reference = None
    start = time.monotonic()
    for n in args.ns:
        g, p = grid(case, n, args.scheme, ky)
        g, ix = central_chain(g)
        p = replace(p, disp_par=args.d)
        pre = stage_coefficients(g, p)
        cap = float(linear_stability_limit(g, p, pre))
        if v is None:
            v = archived(ky)[..., ix, :]
        v = project(v, n, g)
        print(name, n, len(ix), "cap", cap, time.monotonic() - start)
        steps = int(np.ceil(2 / (0.8 * cap)))
        history = []
        for i in range(20):
            v = evolve(v, g, p, pre, 2 / steps, steps)
            v = v / jnp.linalg.norm(v)
            r = rate(v, g, p, pre)
            history.append(r)
            print(n, (i + 1) * 2, r, time.monotonic() - start)
            if r["residual"] < 1e-6:
                break
        summary[n] = {"cap": cap, "history": history}
        if reference is None:
            reference = v, g, p, pre
        first, geometry, params, coeff = reference
        projected = project(v, first.shape[-3], geometry)
        dual_first, phi_first = dual(*reference)
        _, phi_projected = dual(projected, geometry, params, coeff)
        product = (
            measures(first, geometry, params, coeff)[0]
            * measures(projected, geometry, params, coeff)[0]
        )
        summary[n]["overlap_G"] = float(abs(jnp.vdot(dual_first, projected)) / jnp.sqrt(product))
        summary[n]["overlap_phi"] = float(
            abs(jnp.vdot(phi_first, phi_projected))
            / (jnp.linalg.norm(phi_first) * jnp.linalg.norm(phi_projected))
        )
        phi = calculate_phi(g, v, params=p, pre=pre)
        np.savez(args.out / f"{name}-{n}.npz", v=np.asarray(v), phi=np.asarray(phi), ix=ix)
        save(args.out / f"{name}.json", summary)


def replay(out, *, source_dir=None, damping="curvature", strengths=(0.0, 0.1, 1.0)):
    """Evolve the residual-checked native mode on the identical 18-cell SBP grid."""
    stem = (source_dir or out) / "534-native-18-ky1-d1"
    metadata = json.loads(stem.with_suffix(".json").read_text())
    if not metadata["relative_residual"][0] < 1e-4:
        raise ValueError("Unresolved native mode")
    with np.load(str(stem) + "-ritz.npz") as data:
        u = jnp.asarray(data["vecs"][0])
    g, p = grid("534", 18, "sbp_4_2_linked", 1)
    p = replace(p, sbp_damping=damping)
    pre = stage_coefficients(g, p)
    record = {
        "initial": rate(u, g, p, pre),
        "loss": {k: float(v) for k, v in work(u, g, p, pre).items()},
    }
    for d in strengths:
        block = g, replace(p, disp_par=jnp.asarray(d)), pre
        samples = []
        start = 0.0
        v = u
        doubled = u
        for t in (0.001, 0.032):
            steps = round((t - start) / 0.0000625)
            doubled = evolve(doubled, *block, (t - start) / steps, steps)
            v = evolve(v, *block, (t - start) / (steps * 2), steps * 2)
            time_error = np.sqrt(
                np.asarray(measures(doubled - v, *block)) / np.asarray(measures(v, *block))
            )
            amp = np.sqrt(np.asarray(measures(v, *block)) / np.asarray(measures(u, *block)))
            phi = calculate_phi(g, v, params=p, pre=pre)
            target = calculate_phi(g, u, params=p, pre=pre)
            overlap = float(
                abs(jnp.vdot(target, phi)) / (jnp.linalg.norm(phi) * jnp.linalg.norm(target))
            )
            samples.append(
                {
                    "t": t,
                    "ratios": amp.tolist(),
                    "nyquist": share(phi),
                    "overlap": overlap,
                    "time_error": time_error.tolist(),
                }
            )
            start = t
        record[str(d)] = samples
        save(out / f"534-{p.parallel_closure}-{damping}-replay-checked.json", record)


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
