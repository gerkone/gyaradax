"""Interleave compiled Python solver revisions in isolated processes on one GPU.

Both trees need the same installed CUDA library. Run from the candidate root
with the reference source directory as the first argument. Timings include
dispatch of a jitted RK4 step, with coefficients passed dynamically.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def prepare(case):
    import jax
    from solver_cases import benchmark_case

    from gyaradax.backends import create_ops
    from gyaradax.operators.precompute import stage_coefficients
    from gyaradax.solver.rk4 import gkstep_single

    g, geometry, params, state = benchmark_case(case)
    start = perf_counter_ns()
    pre = jax.block_until_ready(stage_coefficients(geometry, params))
    prepared = perf_counter_ns()
    args = (g, geometry, params, state, create_ops(pre, params))
    step = jax.jit(gkstep_single).lower(*args).compile()
    compiled = perf_counter_ns()
    result = jax.block_until_ready(step(*args))
    digest = hashlib.sha256()
    for x in jax.tree.leaves(result):
        value = np.asarray(x)
        if not np.all(np.isfinite(value)):
            raise ValueError("nonfinite RK output")
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    memory = step.memory_analysis()
    hlo = step.as_text()
    if hlo is None or memory is None:
        raise RuntimeError("The benchmark requires compiled HLO and buffer statistics")
    # Compare compiled instruction shapes and operation counts independently of
    # source locations, parameter order and compiler-generated instruction names.
    ops = sorted(re.findall(r"^  (?:ROOT )?%[^ ]+ = (.+? [a-z-]+)\(", hlo, flags=re.MULTILINE))
    signature = hashlib.sha256("\n".join(ops).encode()).hexdigest()
    print(
        json.dumps(
            dict(
                instruction_signature=signature,
                custom_calls=hlo.count(" custom-call("),
                fusions=hlo.count(" fusion("),
                digest=digest.hexdigest(),
                setup_ms=(prepared - start) / 1e6,
                compile_ms=(compiled - prepared) / 1e6,
                temp_bytes=memory.temp_size_in_bytes,
                input_bytes=memory.argument_size_in_bytes,
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        if line.startswith("save "):
            directory = Path(line.strip()[5:])
            for index, leaf in enumerate(jax.tree.leaves(result)):
                np.save(directory / f"{index}.npy", np.asarray(leaf))
            print("saved", flush=True)
            continue
        n = int(line)
        out = result
        start = perf_counter_ns()
        for _ in range(n):
            out = step(*args)
        jax.block_until_ready(out)
        print((perf_counter_ns() - start) / n / 1000, flush=True)


def compare(roots, case, pairs, reverse):
    workers = []
    try:
        for root in reversed(roots) if reverse else roots:
            worker = subprocess.Popen(
                [sys.executable, __file__, "--worker", case],
                cwd=root,
                env=dict(
                    os.environ,
                    # Use the same candidate fixtures when benchmarking either solver.
                    PYTHONPATH=os.pathsep.join((str(root), str(Path.cwd()))),
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                ),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            workers.append(worker)
        if reverse:
            workers.reverse()
        info = []
        for worker in workers:
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError(f"{case} worker exited before reporting its compiled step")
            info.append(json.loads(line))
        print(case, info, flush=True)
        if info[0]["digest"] != info[1]["digest"]:
            with tempfile.TemporaryDirectory() as temp:
                folders = [Path(temp) / str(i) for i in range(2)]
                for w, folder in zip(workers, folders):
                    folder.mkdir()
                    print(f"save {folder}", file=w.stdin, flush=True)
                    if w.stdout.readline().strip() != "saved":
                        raise RuntimeError("Could not export RK outputs")
                for path in folders[0].glob("*.npy"):
                    a, b = [np.load(folder / path.name) for folder in folders]
                    if not np.array_equal(a, b):
                        delta = np.abs(a - b)
                        print(
                            case,
                            path.name,
                            a.shape,
                            "max error",
                            delta.max(),
                            "scale",
                            np.abs(a).max(),
                            flush=True,
                        )
            raise AssertionError(f"{case} RK outputs differ")
        count = 5
        times = np.empty((pairs + 3, 2))
        for i, row in enumerate(times):
            for j in (i % 2, 1 - i % 2):
                w = workers[j]
                print(count, file=w.stdin, flush=True)
                row[j] = float(w.stdout.readline())
            if i == 0:
                count = max(3, min(256, int(100000 / row.mean())))
        old, new = times[3:].T
        changes = np.percentile(100 * (new / old - 1), [10, 50, 90])
        print(
            f"{case} bitwise equal, medians {np.median(old):.2f}/{np.median(new):.2f} us, "
            f"paired change p10/p50/p90 (%) {changes}",
            flush=True,
        )
    finally:
        for w in workers:
            w.stdin.close()
        for w in workers:
            w.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--reverse", action="store_true", help="Start candidate worker first")
    parser.add_argument("reference", nargs="?", type=Path)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument(
        "--cases", nargs="+", default=["es", "ds", "collisions", "curvature", "upwind", "nonlinear"]
    )
    args = parser.parse_args()
    if args.worker:
        prepare(args.worker)
    elif args.reference and args.pairs >= 2:
        roots = (args.reference.resolve(), Path.cwd())
        libs = [root / "gyaradax/backends/cuda_kernels/libgyaradax_cuda.so" for root in roots]
        if libs[0].read_bytes() != libs[1].read_bytes():
            parser.error("Both trees must use identical CUDA binaries")
        for case in args.cases:
            compare(roots, case, args.pairs, args.reverse)
    else:
        parser.error("Provide a reference tree and at least two pairs")
