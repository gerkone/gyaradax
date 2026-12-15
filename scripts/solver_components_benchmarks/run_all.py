#!/usr/bin/env python3
"""Run all solver component benchmarks and print a summary table.

Usage:
    PYTHONPATH=. JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache \
      python solver_components_benchmarks/run_all.py --device 1
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import component_parser

_runtime_parser = component_parser()

from gyaradax.core.jax_config import enable_x64

enable_x64()


COMPONENTS = [
    ("C1 _apply_parallel", "bench_apply_parallel"),
    ("C2 _apply_vpar", "bench_apply_vpar"),
    ("C3 linear_rhs", "bench_linear_rhs"),
    ("C4 nonlinear_term_iii", "bench_nonlinear"),
    ("C5 _compute_phi", "bench_phi_solve"),
    ("C6 pack/unpack_spectrum", "bench_pack_spectrum"),
    ("C7 gkstep_single", "bench_rk4_step"),
]


def main():
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()

    import subprocess

    for label, module_name in COMPONENTS:
        print(f"\n>>> Running {label}...")
        script_path = Path(__file__).parent / f"{module_name}.py"
        cmd = [
            sys.executable,
            str(script_path),
            "--device",
            str(args.device),
            "--config",
            args.config,
        ]
        if args.mp:
            cmd.append("--mp")

        env = os.environ.copy()
        env["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

        subprocess.run(cmd, check=True, env=env)

    print(f"\n{'='*60}")
    print("All component benchmarks complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
