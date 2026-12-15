#!/usr/bin/env python3
"""JAX vpar stencils, separately and fused in pairs."""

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

from common import BASELINES_DIR, check_accuracy, load_setup, measure_stencil
from gyaradax.backends import create_ops
from gyaradax.operators.stencils import VPAR_D1, VPAR_D4


def run(config=COMPONENT_CONFIG, mixed_precision=False):
    df, _, _, params, pre = load_setup(config, mixed_precision)
    ops = create_ops(pre, replace(params, backend="jax"))
    baseline = BASELINES_DIR / "apply_vpar.npz"
    d1, d4 = tuple(VPAR_D1), tuple(VPAR_D4)
    single = jax.jit(ops._apply_vpar, static_argnums=1)
    dual = jax.jit(ops._apply_vpar_dual, static_argnums=(1, 2))
    for label, coeffs in (("d1", d1), ("d4", d4)):
        check_accuracy(single(df, coeffs), baseline, f"output_{label}")
        measure_stencil(f"vpar {label}", single, df, coeffs)
    first, fourth = dual(df, d1, d4)
    check_accuracy(first, baseline, "output_d1")
    check_accuracy(fourth, baseline, "output_d4")
    measure_stencil("vpar dual", dual, df, d1, d4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config, args.mp)
