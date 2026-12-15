#!/usr/bin/env python3
"""C5: _compute_phi — kinetic/adiabatic phi solve."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import COMPONENT_CONFIG, component_parser

_runtime_parser = component_parser()

import jax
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
from gyaradax.operators.fields import _compute_phi


def run(config=COMPONENT_CONFIG, mixed_precision=False):
    print(f"\n{'=' * 60}")
    print("C5: _compute_phi  (phi solve)")
    print(f"{'=' * 60}")

    df, phi, geom, params, pre = load_setup(config, mixed_precision)

    baseline = BASELINES_DIR / "phi_solve.npz"

    # Define the timed function with production code
    @jax.jit
    def fn(d, pr):
        return _compute_phi(d, geom, params, pr)

    out = fn(df, pre)
    rel_l2 = check_accuracy(out, baseline, "output")

    print("  [XLA] Analyzing cost...")
    flops, bytes_rw = analyze_cost(fn, df, pre)

    mean_ms, std_ms = BenchTimer(lambda d=df, pr=pre: fn(d, pr).block_until_ready()).run()
    print(f"  timing: {mean_ms:.3f} ± {std_ms:.3f} ms")
    roofline_report("_compute_phi", mean_ms, flops, bytes_rw)

    return {"mean_ms": mean_ms, "rel_l2": rel_l2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config, args.mp)
