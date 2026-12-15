"""Small FP64 production-stage tests for the characteristic SBP pair."""

import argparse
import os
import platform
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from gyaradax.backends import create_ops
from gyaradax.core.config import ParallelClosure
from gyaradax.core.params import GKParams, gkparams_from_config
from gyaradax.geometry import compute_geometry, compute_geometry_from_config
from gyaradax.interop.case import config_from_case
from gyaradax.interop.gkw.input import read_input
from gyaradax.io.gkw import load_geometry
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.operators.sbp_parallel import _gyro_field, _third, _upwind_flux
from gyaradax.solver.cfl import linear_stability_limit
from gyaradax.solver.krylov import slice_ky_geometry
from verification.sbp_slab import evolve
from workflows.core import write_json
from workflows.sbp.archive import central_chain, data_directory, grid
from workflows.sbp.modes import replay


def periodic(ns=18):
    """Unit speed, unit length. Test actual periodic SBP rows, including the SAT."""
    from gyaradax.operators.sbp_parallel import _derivative, _parallel_stencil, block_weights

    w = block_weights(ParallelClosure.SBP_4_2_LINKED, ns)
    links = np.zeros((1, 1), dtype=np.int32)
    s = _parallel_stencil(ParallelClosure.SBP_4_2_LINKED, w / ns, links, links)
    s = jax.tree.map(jnp.asarray, s)
    eye = jnp.eye(ns)[:, :, None, None]
    D = np.asarray(_derivative(eye, s))[:, :, 0, 0].T
    L = np.asarray(_third(eye, s))[:, :, 0, 0].T
    R = (L.T @ L) * ns / (64 * w[:, None])
    _, sigma, vh = np.linalg.svd(D)
    assert np.sum(sigma < 1e-10) == 2
    c = vh[-1] * (w @ vh[-2]) - vh[-2] * (w @ vh[-1])
    np.testing.assert_allclose(D @ c, 0, atol=1e-12)
    np.testing.assert_allclose((D - R) @ np.ones(ns), 0, atol=1e-12)
    assert np.linalg.matrix_rank(D - R) == ns - 1

    def loss(u):
        return np.vdot(w * u, R @ u).real / np.vdot(w * u, u).real

    return {"extra": float(loss(c)), "smooth": float(loss(np.exp(2j * np.pi * np.arange(ns) / ns)))}


def setup(case, ns):
    if case == "534":
        geo, p = grid(case, ns, "sbp_4_2_linked", 13)
        geo, ix = central_chain(geo)
        path = data_directory("GYARADAX_SBP_MODES") / f"534-sbp_4_2-branch13-d0-{ns}.npz"
        with np.load(path) as mode:
            np.testing.assert_array_equal(mode["ix"], ix)
            return geo, p, jnp.asarray(mode["v"])
    if case == "3559":
        run = data_directory("GYARADAX_SBP_3559")
        cfg = OmegaConf.load(run / "config.yaml")
        geo = load_geometry(str(cfg.run.data_dir))
        with np.load(run / "step_008000.npz") as checkpoint:
            u = jnp.asarray(checkpoint["df"])
    else:
        archive_path = "gkw_ref/benchmarks/beta/beta_bench.tar.gz"
        with tarfile.open(archive_path) as archive, TemporaryDirectory() as tmp:
            deck = Path(tmp) / "input.dat"
            deck.write_bytes(archive.extractfile(case).read())
            model = read_input(str(deck), case)
        cfg = OmegaConf.create(config_from_case(replace(model, ns=ns)))
        geo = slice_ky_geometry(compute_geometry_from_config(cfg), 1)
        u = None
    p = gkparams_from_config(
        cfg,
        backend="jax",
        mixed_precision=False,
        adaptive_dt=False,
        parallel_closure="sbp_4_2_linked",
        fused_linear=False,
        linear_arith="fp64",
    )
    return species_geometry(geo, p), p, u


@jax.jit
def diagnose(u, geo, p, pre):
    ops = create_ops(pre, p)
    r, phi, a, b = ops.linear_stage(u, geo, p)
    s = pre.sbp
    h = g_to_f(u, a, p, pre) + s.maxwell * _gyro_field(phi, b, pre)
    dual = h * s.mass * s.norm
    norm = jnp.vdot(dual, u).real
    lam = jnp.vdot(u, r) / jnp.vdot(u, u)
    result = {
        "gamma": lam.real,
        "imag": lam.imag,
        "residual": jnp.linalg.norm(r - lam * u) / jnp.linalg.norm(u),
        "energy2": norm,
        "work": jnp.vdot(dual, r).real / norm,
        "phi": jnp.linalg.norm(phi),
        "apar": 0.0 if a is None else jnp.linalg.norm(a),
    }
    if p.sbp_damping == "upwind":
        d = _third(s.amplitude * h, s)
        result["unit_loss"] = jnp.vdot(d, _upwind_flux(d, s)).real / (64 * norm)
    return result


@jax.jit
def box_budget(u, geo, p, pre):
    ops = create_ops(pre, p)
    s = pre.sbp
    r, phi, a, b = ops.linear_stage(u, geo, p)
    nl = ops.nonlinear_term_iii(u, phi, geo, apar=a, bpar=b)
    h = g_to_f(u, a, p, pre) + s.maxwell * _gyro_field(phi, b, pre)
    dual = h * s.mass * s.norm * geo["parseval"]
    d = _third(s.amplitude * h, s)
    sink = p.disp_par * jnp.vdot(d * geo["parseval"], _upwind_flux(d, s)).real / 64
    transfers = (dual.conj() * nl).real
    return jnp.array(
        [
            jnp.vdot(dual, u).real / 2,
            -jnp.vdot(dual, r).real,
            sink,
            transfers.sum(),
            abs(transfers).sum(),
            jnp.linalg.norm(nl) / jnp.linalg.norm(r),
        ]
    )


def nonlinear(args):
    """Undriven EM decay. Compare integrated work against the production RK4 trajectory."""
    from scipy.integrate import simpson

    geo = compute_geometry(
        q=1.5,
        shat=0.35,
        eps=0.12,
        ns=16,
        nkx=9,
        nky=5,
        signB=-1.0,
        nvpar=8,
        nmu=4,
        ikxspace=1,
        krhomax=1.0,
    )
    p = GKParams(
        parallel_closure="sbp_4_2_linked",
        sbp_damping="upwind",
        backend="jax",
        mixed_precision=False,
        non_linear=True,
        adaptive_dt=False,
        drive_scale=0.0,
        nlapar=True,
        nlbpar=True,
        beta=0.01,
        adiabatic_electrons=False,
        disp_par=jnp.asarray(0.0),
        disp_x=0.0,
        disp_y=0.0,
        disp_vp=0.0,
        mas=jnp.array([1.0, 0.04]),
        vthrat=jnp.array([1.0, 5.0]),
        signz=jnp.array([1.0, -1.0]),
        de=jnp.ones(2),
        tmp=jnp.ones(2),
        rlt=jnp.zeros(2),
        rln=jnp.zeros(2),
    )
    geo = species_geometry(geo, p)
    pre = stage_coefficients(geo, p)
    rng = np.random.default_rng(42)
    shape = np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape)
    g = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    g[..., 0] = (g[..., 0] + g[..., ::-1, 0].conj()) / 2
    g[..., pre.grid.ixzero, pre.grid.iyzero] = 0
    initial = 0.02 * pre.species.fmaxwl * jnp.asarray(g)
    results = {}
    for strength in args.strength:
        q = replace(p, disp_par=jnp.asarray(strength))
        cap = float(linear_stability_limit(geo, q, pre))
        u = initial
        samples = []
        dt = 0.0005
        assert dt < cap / 2
        for i in range(65):
            if i:
                u = evolve(u, geo, q, pre, dt, 4)
            samples.append(np.asarray(box_budget(u, geo, q, pre)))
        half = evolve(initial, geo, q, pre, dt / 2, 512)
        energy, loss, sink, net, transfer, ratio = np.array(samples).T
        assert np.all(np.diff(energy) < 0) and np.min(loss - sink) >= -1e-10
        assert np.max(abs(net) / transfer) < 1e-11
        removed = simpson(loss, dx=4 * dt)
        record = {
            "energy_ratio": energy[-1] / energy[0],
            "cap": cap,
            "sink_fraction": simpson(sink, dx=4 * dt) / removed,
            "balance": abs(energy[-1] - energy[0] + removed) / energy[0],
            "bracket_residual": max(abs(net) / transfer),
            "min_bracket_ratio": min(ratio),
            "timestep_error": float(jnp.linalg.norm(u - half) / jnp.linalg.norm(half)),
        }
        print(strength, record)
        results[str(strength)] = record
        write_json(args.out / "nonlinear-sbp_4_2_linked.json", results)


def scan(args, ns):
    geo, p, initial = setup(args.case, ns)
    p = replace(p, sbp_damping=args.form, disp_par=jnp.asarray(0.0))
    pre = stage_coefficients(geo, p)
    s = pre.sbp
    if initial is None:
        envelope = jnp.exp(-(geo["sgrid"][:, None, None] ** 2) * 4)
        initial = (
            jnp.broadcast_to(
                pre.species.fmaxwl * envelope,
                np.broadcast_shapes(pre.species.fmaxwl.shape, pre.species.bessel.shape),
            )
        ).astype(complex)
    initial = initial / jnp.linalg.norm(initial)
    rows = []
    summary = {
        "host": platform.node(),
        "jax": jax.__version__,
        "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "device": jax.devices()[0].device_kind,
        "case": args.case,
        "shape": list(initial.shape),
        "scheme": "sbp_4_2_linked",
        "form": args.form,
        "beta": float(p.beta),
        "ds": float(pre.grid.sgr_dist),
        "volume_bytes": sum(v.nbytes for v in jax.tree.leaves((s.volume_basis, s.volume_upwind))),
        "rows": rows,
    }
    print(summary)
    name = f"{args.case}-sbp_4_2_linked-{args.form}-{initial.shape[-3]}"

    def measure(u, param):
        return {k: float(v) for k, v in diagnose(u, geo, param, pre).items()}

    zero = measure(initial, p)
    for strength in args.strength:
        q = replace(p, disp_par=jnp.asarray(strength))
        cap = float(linear_stability_limit(geo, q, pre))
        interval = 0.25 if args.case == "3559" else 2.0
        # The fast native checkpoint needs a phase-accurate step well below the RK limit.
        target = min(0.75 * cap, 0.0005) if args.case == "3559" else 0.75 * cap
        steps = int(np.ceil(interval / target))

        start = measure(initial, q)
        assert start["energy2"] > 0
        if args.form == "upwind":
            assert start["unit_loss"] > 0
            np.testing.assert_allclose(
                start["work"] + strength * start["unit_loss"], zero["work"], atol=1e-9
            )
        u = initial
        hist = []
        print(name, strength, cap, start)
        for i in range(args.windows):
            u = evolve(u, geo, q, pre, interval / steps, steps)
            if args.case != "3559":
                u /= jnp.linalg.norm(u)
            d = measure(u, q)
            d.update(
                time=(i + 1) * interval,
                overlap=float(abs(jnp.vdot(initial, u)) / jnp.linalg.norm(u)),
            )
            hist.append(d)
            if args.case != "3559" and d["residual"] < 1e-6:
                break
        if args.case == "3559":
            half = evolve(initial, geo, q, pre, interval / (2 * steps), 2 * steps * args.windows)
            hist[-1]["relative_dt_error"] = (
                measure(u - half, q)["energy2"] / measure(half, q)["energy2"]
            ) ** 0.5
        print("final", hist[-1])
        rows.append(
            {
                "strength": strength,
                "cap": cap,
                "dt": interval / steps,
                "steps": steps,
                "start": start,
                "history": hist,
            }
        )
        write_json(args.out / f"{name}.json", summary)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=["534", "scalar", "nonlinear", "cutoff", "3559", "beta01", "beta05", "beta10"],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--form", choices=["curvature", "upwind"], default="upwind")
    parser.add_argument("--ns", type=int, nargs="+")
    parser.add_argument("--strength", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--windows", type=int, default=70)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if min(args.strength) < 0 or not np.isfinite(args.strength).all() or args.windows < 1:
        parser.error("Use finite nonnegative strengths and at least one window")
    if args.case == "scalar":
        write_json(args.out / "scalar.json", {"sbp_4_2_linked": periodic()})
        raise SystemExit
    if args.case == "nonlinear":
        if args.form != "upwind":
            parser.error("The nonlinear budget requires --form upwind")
        nonlinear(args)
        raise SystemExit
    if args.case == "cutoff":
        replay(
            args.out,
            source_dir=data_directory("GYARADAX_SBP_MODES"),
            damping=args.form,
            strengths=args.strength,
        )
        raise SystemExit
    if args.case == "3559" and args.ns is not None:
        parser.error("3559 uses the fixed checkpoint grid")
    for n in args.ns or [{"534": 18, "3559": 96}.get(args.case, 112)]:
        scan(args, n)
