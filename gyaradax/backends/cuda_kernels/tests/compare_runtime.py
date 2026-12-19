"""Interleave two ABI-compatible CUDA builds on the same device and seeded inputs.

Run from the repository root with ``PYTHONPATH=.``. Both builds use the
same Python backend. Optionally compare two collision plans in a single build.
"""

import argparse
import ctypes
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import jax
import numpy as np
from jax import ffi

from gyaradax.backends import create_ops
from gyaradax.backends.cuda import library
from gyaradax.backends.planning import CollisionStrategy, RKStrategy
from gyaradax.operators.fields import sbp_stage_fields
from gyaradax.operators.precompute import stage_coefficients


class Library:
    def __init__(self, path, prefix):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.prefix = prefix
        self.call = ffi.ffi_call
        self.registered = set()

    def redirect(self, name, *args, **kwargs):
        if name not in self.registered:
            library.register_targets(self.lib, (name,), self.prefix)
            self.registered.add(name)
        return self.call(self.prefix + name, *args, **kwargs)

    def compile(self, stage, inputs):
        with patch.object(ffi, "ffi_call", self.redirect):
            lowered = jax.jit(lambda *xs: stage(*xs)).lower(*inputs)
        if self.prefix not in lowered.as_text():
            raise RuntimeError(f"No {self.prefix} calls in the lowered stage")
        return lowered.compile()


def output_error(label, a, b, tolerance):
    """Check each output against its own peak magnitude before starting the timer."""
    worst = 0.0
    if jax.tree.structure(a) != jax.tree.structure(b):
        raise AssertionError(f"{label} output structures differ")
    for i, (x, y) in enumerate(zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError(f"{label} output {i} layout differs")
        x, y = np.asarray(x), np.asarray(y)
        if not np.issubdtype(x.dtype, np.inexact):
            np.testing.assert_array_equal(x, y)
            continue
        scale = np.max(np.abs(x), initial=0)
        error = np.max(np.abs(x - y), initial=0)
        if not np.isfinite(scale) or not np.isfinite(error) or error > tolerance * scale:
            raise AssertionError(f"{label} output {i} max error {error}, reference peak {scale}")
        if scale:
            worst = max(worst, error / scale)
    return worst


def measure(label, functions, inputs, pairs, tolerance):
    a, b = [jax.block_until_ready(f(*inputs)) for f in functions]
    error = output_error(label, a, b, tolerance)

    def elapsed(f, count):
        out = None
        start = perf_counter_ns()
        for _ in range(count):
            out = f(*inputs)
        jax.block_until_ready(out)
        return (perf_counter_ns() - start) / count / 1000

    # Target at least 12 ms per batch where practical. Alternate order to
    # reduce the influence of clock drift. Exclude two warm-up pairs.
    count = max(3, min(256, int(12000 / elapsed(functions[0], 8))))
    times = np.empty((pairs + 2, 2))
    for i, row in enumerate(times):
        for j in (i % 2, 1 - i % 2):
            row[j] = elapsed(functions[j], count)
    old, new = times[2:].T
    lo, mid, hi = np.percentile(100 * (new / old - 1), [10, 50, 90])
    print(
        f"{label} peak-relative error {error:.3g}, medians {np.median(old):.2f} / {np.median(new):.2f} us, "
        f"paired change p10/p50/p90 {lo:+.2f}/{mid:+.2f}/{hi:+.2f}%",
        flush=True,
    )
    return a


def compare(case, libraries, grid, args):
    sbp = case in ("curvature", "upwind")
    from solver_cases import benchmark_case

    g, geom, params, _ = benchmark_case(case, shape=grid, collisions=args.collisions)
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, params)
    plan = ops.plan(g, params)
    if plan.rk is RKStrategy.EXPLICIT and case != "em":
        raise RuntimeError(f"Fused RK unavailable for {case}")

    baseline = plan
    if args.separate_collisions:
        if plan.collisions is not CollisionStrategy.FUSED:
            raise RuntimeError("The candidate must fuse the SBP collision stencil")
        baseline = replace(plan, collisions=CollisionStrategy.JAX)

    def stage(x, acc, ops, *, plan):
        if case == "em":
            return ops.linear_stage(x, geom, params, plan=plan)
        if sbp:
            moments, fields = sbp_stage_fields(x, params, ops.pre)
        else:
            moments, fields = None, ops.compute_fields(x, geom, params)
        return ops.rk_stage(x, fields, params, x, acc, 0.01, 0.03, moments, plan=plan)

    inputs = (g, 2 * g, ops)
    label = case + (" linear" if case == "em" else " RK")
    timed = partial(measure, pairs=args.pairs, tolerance=args.tolerance)
    functions = [
        lib.compile(partial(stage, plan=p), inputs)
        for lib, p in zip(libraries, (baseline, plan), strict=True)
    ]
    timed(label, functions, inputs)
    if args.isolated:
        # Capture actual operands and aliases at each eager FFI boundary.
        # Feed the verified baseline result into the following operation.
        def capture(name, *args, **kwargs):
            calls = [lib.redirect(name, *args, **kwargs) for lib in libraries]

            def run(*xs, **attrs):
                def compile_one(call):
                    return jax.jit(lambda *ys: call(*ys, **attrs)).lower(*xs).compile()

                return timed(f"{case} {name}", [compile_one(f) for f in calls], xs)

            return run

        with patch.object(ffi, "ffi_call", capture):
            stage(*inputs, plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    cases = ("es", "ds", "em", "collisions", "curvature", "upwind")
    parser.add_argument("cases", nargs="+", choices=cases)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--isolated", action="store_true", help="also time individual RK FFI calls")
    parser.add_argument(
        "--grid",
        nargs=5,
        type=int,
        action="append",
        metavar=("NV", "NMU", "NS", "NKX", "NKY"),
        help="repeat to compare multiple stencil grids",
    )
    parser.add_argument("--collisions", action="store_true", help="include the collision operator")
    parser.add_argument(
        "--separate-collisions",
        action="store_true",
        help="compare a separate JAX collision pass with fused SBP collisions",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=5e-14,
        help="maximum error relative to each output's peak magnitude",
    )
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("tolerance must be finite and nonnegative")
    if args.separate_collisions:
        if args.isolated or set(args.cases) - {"curvature", "upwind"}:
            parser.error("--separate-collisions requires whole SBP stages")
        args.collisions = True
    if any(min(grid) < 1 for grid in args.grid or []):
        parser.error("grid dimensions must be positive")
    if args.pairs < 2:
        parser.error("use at least two pairs to exercise both orders")
    library.LIB_PATH = args.candidate.resolve()
    library.register_ffi()
    print(jax.devices("cuda")[0], args.pairs, "pairs", flush=True)
    libraries = [Library(args.baseline, "baseline_"), Library(args.candidate, "candidate_")]
    if args.collisions:
        print("Collisions enabled", flush=True)
    for grid in args.grid or [None]:
        if grid:
            print("Grid", *grid, flush=True)
        for case in args.cases:
            compare(case, libraries, grid, args)
            jax.clear_caches()


if __name__ == "__main__":
    main()
