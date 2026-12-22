"""Synchronized component timings and external GKW reference measurements."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np

from gyaradax.backends._jax import JAXOps
from gyaradax.backends.jax.spectral import _pack_full_z2z, _z2z_inputs
from gyaradax.backends.jax.stencils import StencilTable
from gyaradax.io.gkw import load_gkw_table
from gyaradax.operators import stencils
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import pack_half_spectrum, unpack_half_spectrum
from gyaradax.solver.rk4 import gkstep_single


def gkw_timings(directory):
    """Read GKW's region totals and outer-loop times without assuming a step count per loop."""
    root = Path(directory)
    result = {}
    regions = root / "perform.dat"
    if regions.is_file():
        totals = {}
        for line in regions.read_text().splitlines():
            try:
                label, count, elapsed, share = line.rsplit(None, 3)
                calls, seconds, pct = int(count), float(elapsed), float(share)
            except ValueError:
                continue
            if np.isfinite(seconds) and np.isfinite(pct):
                totals[label.strip()] = {"calls": calls, "seconds": seconds, "percent": pct}
        if totals:
            result["regions"] = totals
    loops = load_gkw_table(root / "perfloop.dat", optional=True)
    if loops is not None:
        seconds = loops[:, 1]
        result["loops"] = {
            "seconds": seconds.tolist(),
            "mean_s": float(seconds.mean()),
            "std_s": float(seconds.std()),
            "total_s": float(seconds.sum()),
        }
    if not result:
        raise ValueError(f"No GKW measurements in {root} (perform.dat or perfloop.dat)")
    jobs = {}
    for path in sorted(root.glob("slurm-*.out")):
        log = path.read_text(errors="replace")
        job = {key: int(count) for key, count in re.findall(r"(numtasks|numnodes)=(\d+)", log)}
        if match := re.search(r"Running on master node:\s+(\S+)", log):
            job["node"] = match.group(1)
        if job:
            jobs[path.name] = job
    if jobs:
        result["slurm"] = jobs
    return result


def _stencil_cases(ops, df, component):
    if ops.pre.native is None or not isinstance(ops, JAXOps) or ops.mesh is not None:
        if component != "all":
            raise ValueError("Isolated stencils require unsharded native JAX")
        return

    def parallel(op, field, second=None):
        tables = op.pre.native

        def apply(x, streaming, y):
            first = StencilTable(streaming.s_upar_tab, tables.par_stencil_class)
            if y is None:
                return op._apply_parallel(x, first)
            other = StencilTable(streaming.s_t7_tab, tables.par_stencil_class)
            return op._apply_parallel_dual(x, y, first, other)

        run = jax.vmap(apply) if field.ndim == 6 else apply
        return run(field, tables.streaming, second)

    def velocity(op, field):
        def apply(x):
            return op._apply_vpar_dual(x, stencils.VPAR_D1, stencils.VPAR_D4)

        return jax.vmap(apply)(field) if field.ndim == 6 else apply(field)

    if component in ("all", "parallel"):
        yield "parallel", parallel, (ops, df)
        yield "parallel_pair", parallel, (ops, df, df)
    if component in ("all", "vpar"):
        yield "vpar_d1", lambda op, x: velocity(op, x)[0], (ops, df)
        yield "vpar_d4", lambda op, x: velocity(op, x)[1], (ops, df)
        yield "vpar_pair", velocity, (ops, df)


def _cases(solver, state, component, steps):
    """Pass arrays and bound operators as JIT arguments to avoid constant-folding the workload."""
    ops, params, geom = solver.ops, solver.params, solver.geometry
    df, history = state
    if component in ("all", "parallel", "vpar"):
        yield from _stencil_cases(ops, df, component)

    if component in ("all", "fields"):
        yield "fields", lambda op, x, g, p: op.compute_fields(x, g, p), (ops, df, geom, params)
    if component in ("all", "linear", "nonlinear"):
        phi, apar, bpar = ops.compute_fields(df, geom, params)
        if component in ("all", "linear"):
            f = g_to_f(df, apar, params, solver.pre)
            yield "linear", lambda op, *a: op.linear_rhs(*a), (ops, f, phi, params, apar, bpar)
            del f
        if component in ("all", "nonlinear"):

            def bracket(op, x, potential, a, b):
                return op.nonlinear_term_iii(x, potential, apar=a, bpar=b)

            yield "nonlinear", bracket, (ops, df, phi, apar, bpar)

    if component in ("all", "spectrum"):
        grid = solver.pre.spectral
        modes = df[..., 0, :, :]

        nky = modes.shape[-1]
        pack = partial(
            _pack_full_z2z,
            mrad=grid.mrad,
            mphi=grid.mphi,
            mphiw3=grid.mphiw3,
            nky=nky,
            dtype=np.complex64 if params.mixed_precision else np.complex128,
        )
        yield "pack", pack, (modes, *_z2z_inputs(solver.pre))

        # Unpack consumes the real forward FFT's half spectrum. Prepare its input outside timing.
        half = pack_half_spectrum(modes, grid.jind, grid.mrad, grid.mphiw3)
        yield "unpack", partial(unpack_half_spectrum, nky=nky), (half, grid.jind)
        del half

    if component in ("all", "rk4"):

        def advance(op, x, g, p, h):
            def step(carry, _):
                y, _, new = gkstep_single(carry[0], g, p, carry[1], op)
                return (y, new), None

            if steps == 1:
                y, (phi, _), _ = gkstep_single(x, g, p, h, op)
                return y, phi
            return jax.lax.scan(step, (x, h), None, length=steps)[0]

        for mode in ("linear", "nonlinear"):
            p = replace(params, non_linear=mode == "nonlinear")
            yield f"rk4_{mode}_{steps}", advance, (ops, df, geom, p, history)


def _check(path, arrays, tolerance):
    with np.load(path) as reference:
        if len(reference.files) != len(arrays):
            raise ValueError(f"{path}: different number of outputs")
        worst = 0.0
        for i, value in enumerate(arrays):
            expected = reference[f"arr_{i}"]
            if value.shape != expected.shape:
                raise ValueError(f"{path}: {value.shape} != {expected.shape}")
            norm = np.linalg.norm(expected)
            error = np.linalg.norm(np.asarray(value) - expected) / (norm or 1.0)
            if not np.isfinite(error) or error > tolerance:
                raise ValueError(
                    f"{path} output {i}: relative L2 error {error:.3g} exceeds {tolerance}"
                )
            worst = max(worst, float(error))
        return worst


def benchmark_components(solver, state, args):
    """Time each compiled call from the same input. Baseline I/O stays outside timing."""
    results = {}
    if args.write_baselines:
        Path(args.write_baselines).mkdir(parents=True, exist_ok=True)
    for name, function, inputs in _cases(solver, state, args.component, args.steps):
        run = jax.jit(function)
        start = time.perf_counter()
        jax.block_until_ready(run(*inputs))
        warmup = time.perf_counter() - start
        times = []
        for trial in range(args.blocks):
            start = time.perf_counter()
            output = jax.block_until_ready(run(*inputs))
            times.append(time.perf_counter() - start)
            if trial + 1 < args.blocks:
                del output
        results[name] = {"seconds": times, "median_s": float(np.median(times)), "warmup_s": warmup}
        print(f"  {name}: {1e3 * np.median(times):.4f} ms")
        arrays = jax.tree.leaves(output)
        if args.write_baselines:
            np.savez(Path(args.write_baselines) / f"{name}.npz", *arrays)
        if args.check_baselines:
            path = Path(args.check_baselines) / f"{name}.npz"
            error = _check(path, arrays, args.rtol)
            results[name]["max_relative_l2"] = error
            print(f"    max relative L2 error {error:.3g}")
        del arrays, output
    return results
