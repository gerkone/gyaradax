#!/usr/bin/env python3
"""C3: linear_rhs — full linear operator (all terms, all species)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import COMPONENT_CONFIG, component_parser

_runtime_parser = component_parser()

import jax
from dataclasses import replace
from gyaradax.core.jax_config import enable_x64

enable_x64()

from common import (
    load_setup,
    BenchTimer,
    roofline_report,
    check_accuracy,
    analyze_cost,
    BASELINES_DIR,
)


def run(config=COMPONENT_CONFIG, mixed_precision=False):
    print(f"\n{'=' * 60}")
    print("C3: linear_rhs  (full linear operator)")
    print(f"{'=' * 60}")

    df, phi, geom, params, pre = load_setup(config, mixed_precision)
    baseline = BASELINES_DIR / "linear_rhs.npz"

    from gyaradax.backends import create_ops

    results = {}
    for backend in ["jax", "cuda"]:
        print(f"\n  -- Backend: {backend.upper()}")
        try:
            ops = create_ops(pre, replace(params, backend=backend, mixed_precision=mixed_precision))
        except Exception as e:
            print(f"     [SKIP] {backend} not available: {e}")
            continue

        @jax.jit
        def fn(d, p):
            return ops.linear_rhs(d, p, geom, params)

        out = fn(df, phi)
        rel_l2 = check_accuracy(out, baseline, "output")

        print("     [XLA] Analyzing cost...")
        flops, bytes_rw = analyze_cost(fn, df, phi)

        mean_ms, std_ms = BenchTimer(lambda d=df, p=phi: fn(d, p).block_until_ready()).run()
        print(f"     timing: {mean_ms:.3f} ± {std_ms:.3f} ms")

        r = roofline_report(f"linear_rhs ({backend})", mean_ms, flops, bytes_rw)
        r["rel_l2"] = rel_l2
        results[backend] = r

    if "jax" in results and "cuda" in results:
        speedup = results["jax"]["mean_ms"] / results["cuda"]["mean_ms"]
        print(f"\n  Final Speedup (CUDA vs JAX): {speedup:.2f}x")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config, args.mp)
