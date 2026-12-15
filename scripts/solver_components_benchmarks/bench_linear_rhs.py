#!/usr/bin/env python3
"""C3: linear_rhs — full linear operator (all terms, all species)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import COMPONENT_CONFIG, component_parser

_runtime_parser = component_parser()

import jax
from gyaradax.core.jax_config import enable_x64

enable_x64()

from common import BASELINES_DIR, load_setup, check_accuracy, measure_component, backend_cases
from gyaradax.operators.fields import _compute_phi


def run(config=COMPONENT_CONFIG):
    df, geom, params, pre = load_setup(config)
    phi = _compute_phi(df, geom, params, pre)
    times = {}
    for backend, _, settings, ops in backend_cases(pre, params):

        @jax.jit
        def fn(d, p):
            return ops.linear_rhs(d, p, geom, settings)

        check_accuracy(fn(df, phi), BASELINES_DIR / "linear_rhs.npz", "output")
        times[backend] = measure_component(f"linear_rhs ({backend})", fn, df, phi)

    if "cuda" in times:
        print(f"Speedup (CUDA vs JAX): {times['jax'] / times['cuda']:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config)
