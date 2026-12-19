"""Interleave two ABI-compatible CUDA builds on the same device and seeded inputs.

Run from the repository root with ``PYTHONPATH=.``. Both builds use the
same Python backend. Only the FFI target names differ between compilations.
"""

import argparse
import ctypes
from functools import cache
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import jax
from jax import ffi
import numpy as np

from gyaradax.backends import create_ops
from gyaradax.backends.cuda import library
from gyaradax.backends.planning import RKStrategy
from gyaradax.operators.fields import sbp_stage_fields
from gyaradax.operators.precompute import stage_coefficients


class Library:
    def __init__(self, path, prefix):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.prefix = prefix
        self.call = ffi.ffi_call

    @cache
    def target(self, name):
        target = self.prefix + name
        ffi.register_ffi_target(target, ffi.pycapsule(getattr(self.lib, name)), platform="CUDA")
        return target

    def redirect(self, name, *args, **kwargs):
        return self.call(self.target(name), *args, **kwargs)

    def compile(self, stage, inputs):
        with patch.object(ffi, "ffi_call", self.redirect):
            lowered = jax.jit(lambda *xs: stage(*xs)).lower(*inputs)
        if self.prefix not in lowered.as_text():
            raise RuntimeError(f"No {self.prefix} calls in the lowered stage")
        return lowered.compile()


def measure(label, functions, inputs, pairs):
    a, b = [jax.block_until_ready(f(*inputs)) for f in functions]
    if jax.tree.structure(a) != jax.tree.structure(b):
        raise AssertionError(f"{label} output structures differ")
    for i, (x, y) in enumerate(zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)):
        if (x.shape != y.shape or x.dtype != y.dtype
                or np.asarray(x).tobytes() != np.asarray(y).tobytes()):
            raise AssertionError(f"{label} output {i} differs")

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
    print(f"{label} bitwise equal, medians {np.median(old):.2f} / {np.median(new):.2f} us, "
          f"paired change p10/p50/p90 {lo:+.2f}/{mid:+.2f}/{hi:+.2f}%", flush=True)
    return a


def compare(case, libraries, pairs, isolated, grid, collisions):
    sbp = case in ("curvature", "upwind")
    from solver_cases import benchmark_case

    g, geom, params, _ = benchmark_case(case, shape=grid, collisions=collisions)
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, params)
    plan = ops.plan(g, params)
    if plan.rk is RKStrategy.EXPLICIT and case != "em":
        raise RuntimeError(f"Fused RK unavailable for {case}")

    def stage(x, acc, ops):
        if case == "em":
            return ops.linear_stage(x, geom, params, plan=plan)
        if sbp:
            moments, fields = sbp_stage_fields(x, params, ops.pre)
        else:
            moments, fields = None, ops.compute_fields(x, geom, params)
        return ops.rk_stage(x, fields, params, x, acc, 0.01, 0.03, moments, plan=plan)

    inputs = (g, 2 * g, ops)
    label = case + (" linear" if case == "em" else " RK")
    measure(label, [lib.compile(stage, inputs) for lib in libraries], inputs, pairs)
    if isolated:
        # Capture actual operands and aliases at each eager FFI boundary.
        # Feed the verified baseline result into the following operation.
        def capture(name, *args, **kwargs):
            calls = [lib.redirect(name, *args, **kwargs) for lib in libraries]

            def run(*xs, **attrs):
                def compile_one(call):
                    return jax.jit(lambda *ys: call(*ys, **attrs)).lower(*xs).compile()

                return measure(f"{case} {name}", [compile_one(f) for f in calls], xs, pairs)

            return run

        with patch.object(ffi, "ffi_call", capture):
            stage(*inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    cases = ("es", "ds", "em", "collisions", "curvature", "upwind")
    parser.add_argument("cases", nargs="+", choices=cases)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--isolated", action="store_true", help="also time individual RK FFI calls")
    parser.add_argument("--grid", nargs=5, type=int, action="append",
                        metavar=("NV", "NMU", "NS", "NKX", "NKY"),
                        help="repeat to compare multiple stencil grids")
    parser.add_argument("--collisions", action="store_true",
                        help="include the collision operator")
    args = parser.parse_args()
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
            compare(case, libraries, args.pairs, args.isolated, grid, args.collisions)
            jax.clear_caches()


if __name__ == "__main__":
    main()
