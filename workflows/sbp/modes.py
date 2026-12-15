"""SBP spectrum, mode branches and replay on archived states."""

import json
import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from gyaradax.operators.poisson import calculate_phi, charge_density
from gyaradax.operators.precompute import stage_coefficients
from verification.sbp_slab import evolve
from workflows.core import write_json
from workflows.sbp.archive import archived, central_chain, grid, study_directory
from workflows.sbp.metrics import dual, measures, project, relative, rhs, share, work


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
        write_json(args.out / (name + ".json"), rec)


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
        write_json(args.out / f"{name}.json", summary)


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
        write_json(out / f"534-{p.parallel_closure}-{damping}-replay-checked.json", record)
