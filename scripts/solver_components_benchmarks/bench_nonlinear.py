#!/usr/bin/env python3
"""C4: nonlinear_term_iii — FFT Poisson bracket (ExB nonlinearity)."""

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

from common import BASELINES_DIR, load_setup, check_accuracy, measure_component, backend_cases
from gyaradax.operators.fields import _compute_phi


def run(config=COMPONENT_CONFIG, test_z2z=False):
    """Measure both precisions and compare only completed runs."""
    df, geom, params, pre = load_setup(config)
    phi = _compute_phi(df, geom, params, pre)
    for precision, mp in (("mp", True), ("fp64", False)):
        times = {}
        for backend, mode, _, ops in backend_cases(
            pre, replace(params, mixed_precision=mp), z2z=test_z2z
        ):

            @jax.jit
            def fn(f, p):
                return ops.nonlinear_term_iii(f, p, geom)

            check_accuracy(fn(df, phi), BASELINES_DIR / "nonlinear.npz", f"output_{precision}")
            label = f"nonlinear ({backend}, {mode}, {precision})"
            times[backend, mode] = measure_component(label, fn, df, phi)

        reference = times["jax", "R2C"]
        if ("jax", "Z2Z") in times:
            print(f"{precision} JAX Z2Z vs R2C: {reference / times['jax', 'Z2Z']:.2f}x")
        if ("cuda", "cuFFTDx") in times:
            print(f"{precision} CUDA vs JAX R2C: {reference / times['cuda', 'cuFFTDx']:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    parser.add_argument(
        "--z2z",
        action="store_true",
        help="Test both R2C and Z2Z FFT modes (default: R2C only)",
    )
    args = parser.parse_args()

    run(args.config, args.z2z)
