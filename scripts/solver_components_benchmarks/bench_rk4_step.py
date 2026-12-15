#!/usr/bin/env python3
"""Benchmark RK4 steps and optionally compare compiled scans."""

import argparse
from dataclasses import replace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import component_parser

parser = argparse.ArgumentParser(parents=[component_parser(precision=True)], description=__doc__)
parser.add_argument("--backend", choices=["jax", "cuda"], help="Run only this backend")
parser.add_argument("--z2z", action="store_true", help="Also test the JAX nonlinear Z2Z FFT")
parser.add_argument("--nsteps", type=int, help="Number of RK4 steps in the scan")
parser.add_argument("--sweep", action="store_true", help="Also measure a range of scan lengths")

import jax
import jax.numpy as jnp

from _benchmark import time_calls
from common import (
    BASELINES_DIR,
    analyze_cost,
    backend_cases,
    check_accuracy,
    load_setup,
    measure_component,
)
from gyaradax.solver.rk4 import default_state, gkstep_single


def benchmark_scan(label, step, df, state, single_ms, phase, lengths):
    def body(carry, _):
        new_df, (phi, _), new_state = step(*carry)
        return (new_df, new_state), jnp.linalg.norm(phi.ravel())

    def run(d, s, n):
        return jax.lax.scan(body, (d, s), xs=None, length=n)

    scan = jax.jit(run, static_argnums=2)
    (first, _), _ = scan(df, state, 1)
    check_accuracy(first, BASELINES_DIR / "rk4_step.npz", f"out_df_{phase}")
    for n in lengths:
        _, norms = scan(df, state, n)
        finite = int(jnp.isfinite(norms).sum())
        mean, std = time_calls(scan, df, state, n)
        naive = n * single_ms
        print(
            f"  {n} steps: {mean:.3f} ± {std:.3f} ms total, {mean / n:.3f} ± {std / n:.3f} ms/step"
        )
        print(
            f"  {finite}/{n} finite phi norms, {naive:.3f} ms for {n} single steps, "
            f"speedup {naive / mean:.2f}x"
        )
        flops, size = analyze_cost(scan, df, state, n)
        # XLA may count a loop body only once. Report its estimate without
        # interpreting it as total traffic over all iterations.
        print(f"  {label} scan/{n} XLA estimate: {flops:.3g} FLOPs, {size:.3g} bytes")


def run(args, lengths):
    """Check and time the same single step for the standalone and scan benchmarks."""

    baseline = BASELINES_DIR / "rk4_step.npz"
    if not baseline.exists():
        raise SystemExit(f"Missing {baseline}. Run generate_baselines.py first.")
    df, geom, params, pre = load_setup(args.config, args.mp)
    state = default_state(nky=df.shape[-1])
    for phase in ("linear", "nonlinear"):
        nonlinear = phase == "nonlinear"
        for backend, mode, settings, ops in backend_cases(
            pre,
            replace(params, non_linear=nonlinear),
            backend=args.backend,
            z2z=args.z2z and nonlinear,
        ):
            label = f"{phase} RK4 ({backend}{', ' + mode if nonlinear else ''})"
            print(f"\n{label}")

            def step(d, s):
                return gkstep_single(d, geom, settings, s, ops)

            single = jax.jit(step)
            out_df, (out_phi, _), _ = single(df, state)
            check_accuracy(out_df, baseline, f"out_df_{phase}")
            check_accuracy(out_phi, baseline, f"out_phi_{phase}")
            mean = measure_component(label, single, df, state)
            if lengths:
                benchmark_scan(label, step, df, state, mean, phase, lengths)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.nsteps is not None and args.nsteps < 1:
        parser.error("--nsteps must be positive")
    lengths = [args.nsteps] if args.nsteps else []
    if args.sweep:
        lengths.extend(n for n in (1, 5, 10, 25, 50, 100, 200) if n != args.nsteps)
    run(args, lengths)
