#!/usr/bin/env python3
"""JAX parallel stencils, separately and fused in pairs."""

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
import jax.numpy as jnp

from common import BASELINES_DIR, full_stencil, check_accuracy, load_setup, measure_stencil
from gyaradax.backends import create_ops


def run(config=COMPONENT_CONFIG, mixed_precision=False):
    df, _, _, params, pre = load_setup(config, mixed_precision)
    ops = create_ops(pre, replace(params, backend="jax"))
    single = jax.jit(ops._apply_parallel)
    dual = jax.jit(ops._apply_parallel_dual)
    streaming = full_stencil(pre, pre.native.streaming.s_upar_tab)
    expanded = jnp.broadcast_to(streaming, (9, *df.shape))
    check_accuracy(single(df, expanded), BASELINES_DIR / "apply_parallel.npz", "output")
    measure_stencil("parallel", single, df, expanded)

    gyro_phi = jax.random.normal(jax.random.PRNGKey(42), df.shape).astype(df.dtype)
    t7 = full_stencil(pre, pre.native.streaming.s_t7_tab)
    outputs = dual(df, gyro_phi, streaming, t7)
    for name, out, ref in zip(
        ("streaming", "t7"), outputs, (single(df, streaming), single(gyro_phi, t7)), strict=True
    ):
        error = float(jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref))
        print(f"  dual {name} vs single: rel_l2={error:.2e}")
    measure_stencil("parallel dual", dual, df, gyro_phi, streaming, t7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config, args.mp)
