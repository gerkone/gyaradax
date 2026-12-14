"""Interleave two ABI-compatible CUDA builds on the same device and seeded inputs.

Run from the repository root with PYTHONPATH=.:tests. Both builds use the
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

from conftest import noisy_case
from gyaradax.backends import _cuda, create_ops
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


def compare(case, libraries, pairs, isolated):
    sbp = case in ("curvature", "upwind")
    grid = dict(nvpar=16, nmu=8, ns=18, nkx=43, nky=16) if sbp else dict(
        nvpar=32, nmu=8, ns=16, nkx=85, nky=32
    )
    opts = dict(non_linear=False, adaptive_dt=False, fused_linear=True, disp_par_conserve=0)
    if sbp:
        opts.update(parallel_closure="sbp_4_2_linked", sbp_damping=case, nlapar=True,
                    nlbpar=True, beta=0.01, disp_par_conserve=2)
    if case == "ds":
        opts.update(linear_arith="ds")
    if case == "collisions":
        opts.update(collisions=True, coll_freq=1e-3)
    g, geom, params, _ = noisy_case(
        "kinetic/nonlinear/benchmark.yaml", grid, opts, backend="cuda", mixed_precision=False
    )
    pre = stage_coefficients(geom, params)
    ops = create_ops(pre, "cuda", mixed_precision=False)
    if not ops.supports_rk_fused(g, params, pre):
        raise RuntimeError(f"Fused RK unavailable for {case}")

    def stage(x, acc, coefficients):
        if sbp:
            moments, fields = sbp_stage_fields(x, params, coefficients)
        else:
            moments, fields = None, ops.compute_fields(x, geom, params, coefficients)
        return ops.rk_stage(x, fields, params, coefficients, x, acc, 0.01, 0.03, moments)

    inputs = (g, 2 * g, pre)
    measure(case + " RK", [lib.compile(stage, inputs) for lib in libraries], inputs, pairs)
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
    cases = ("es", "ds", "collisions", "curvature", "upwind")
    parser.add_argument("cases", nargs="+", choices=cases)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--isolated", action="store_true", help="also time individual RK FFI calls")
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("use at least two pairs to exercise both orders")
    _cuda.LIB_PATH = args.candidate.resolve()
    _cuda._register_ffi()
    print(jax.devices("cuda")[0], args.pairs, "pairs", flush=True)
    libraries = [Library(args.baseline, "baseline_"), Library(args.candidate, "candidate_")]
    for case in args.cases:
        compare(case, libraries, args.pairs, args.isolated)
        jax.clear_caches()


if __name__ == "__main__":
    main()
