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

from common import BASELINES_DIR, load_setup, check_accuracy, measure_component
from gyaradax.operators.fields import _compute_phi


def run(config=COMPONENT_CONFIG):
    print(f"\n{'=' * 60}")
    print("C5: _compute_phi  (phi solve)")
    print(f"{'=' * 60}")

    df, geom, params, pre = load_setup(config)

    baseline = BASELINES_DIR / "phi_solve.npz"

    # Define the timed function with production code
    @jax.jit
    def fn(d, pr):
        return _compute_phi(d, geom, params, pr)

    check_accuracy(fn(df, pre), baseline, "output")
    measure_component("_compute_phi", fn, df, pre)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config)
