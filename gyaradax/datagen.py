"""``gyaradax datagen``: run a list of configs as Slurm jobs or on the GPUs of this machine and collect a dataset.

One ``gyaradax run`` per config. A config runs on as many GPUs as its ``sharding`` section asks for
(``n_gpus``, or the product of ``n_gpus_sp/vp/mu``; one GPU without it), taken as an aligned block of the
``--gpus`` list: pairs (1st+2nd, 3rd+4th, ...) for two GPUs, quads for four; ``--per-gpu N`` lets N
one-GPU runs share each GPU. Each config gets the run
directory ``OUT/<name>`` and, with ``--dataset``, the trajectory ``<name>``, whose name is its run id in the
unified dataset (``kv3_00000``: type letter, generation, five digits). A repeat skips the configs
whose run finished, diverged or banded and continues the others from their last snapshot.

Without ``--gpus`` nothing runs here: each unfinished config becomes one Slurm batch job asking for its GPUs
(``--gres=gpu:N``, plus the ``--sbatch`` arguments), and Slurm places the jobs. A job stops its run at the end of the running block
``--slurm-stop`` seconds before its time limit and submits itself again, so a run longer than the queue's limit
continues as a chain of jobs. Configs whose job is still queued or running are skipped.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time

import yaml

EXIT_FILE = "datagen_exit"
# run ids of the unified dataset: a(diabatic) or k(inetic), generation, optional extra letter, five digits
RUN_ID = re.compile(r"^([ak])v\d+[a-z]?_\d{5}(__rt\d+)?$")
# completed, diverged or banded: a repeat skips them; any other code (75: interrupted) resumes
FINAL_CODES = (0, 2, 6)


def _finished(run_dir: str) -> bool:
    try:
        with open(os.path.join(run_dir, EXIT_FILE)) as fh:
            return int(fh.read().strip() or -1) in FINAL_CODES
    except FileNotFoundError:
        return False


def n_gpus(config: str) -> int:
    """GPUs a config runs on, from its ``sharding`` section."""
    with open(config) as fh:
        shard = (yaml.safe_load(fh) or {}).get("sharding") or {}
    if int(shard.get("n_gpus") or 0) > 0:
        return int(shard["n_gpus"])
    return max(1, int(shard.get("n_gpus_sp", 1)) * int(shard.get("n_gpus_vp", 1)) * int(shard.get("n_gpus_mu", 1)))


def run_id_problem(name: str, config: str) -> str | None:
    """Why ``name`` cannot be the run id of the trajectory of ``config``, or None."""
    m = RUN_ID.match(name)
    if m is None:
        return f"{name}: not a run id ({RUN_ID.pattern})"
    with open(config) as fh:
        grid = (yaml.safe_load(fh) or {}).get("grid") or {}
    letter = "a" if grid.get("adiabatic_electrons", True) else "k"
    if m.group(1) != letter:
        return f"{name}: a {'adiabatic' if letter == 'a' else 'kinetic'} run starts with {letter}"
    return None


def _block(gpus: list[str], load: dict[str, int], n: int, per_gpu: int) -> list[str] | None:
    # one-GPU runs share a GPU up to per_gpu at a time; a multi-GPU run takes its whole block alone
    if n == 1:
        return next(([g] for g in gpus if load.get(g, 0) < per_gpu), None)
    for i in range(0, len(gpus) - n + 1, n):
        if not any(load.get(g, 0) for g in gpus[i:i + n]):
            return gpus[i:i + n]
    return None


def _command(config: str, run_dir: str, devices: list[str], args: argparse.Namespace, resume: bool | None = None) -> list[str]:
    cmd = [sys.executable, "-m", "gyaradax", "run"]
    # under slurm the job's CUDA_VISIBLE_DEVICES already names its GPUs
    where = [] if not devices else ["--device", devices[0]] if len(devices) == 1 else ["--device-list", ",".join(devices)]
    if os.path.isfile(os.path.join(run_dir, "config.yaml")) if resume is None else resume:
        cmd += [run_dir, *where]
    else:
        cmd += [config, *where, "--output-dir", run_dir]
        if args.dataset:
            cmd += ["--dataset", args.dataset, "--dataset-name", os.path.basename(run_dir)]
    return cmd + shlex.split(args.args or "")


BATCH = """#!/bin/bash
# gyaradax datagen: {name}
cd {cwd}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
time_up=0
# usr1 comes before the time limit: stop after the running block, then submit again
trap 'time_up=1; kill -TERM $pid' USR1
trap 'kill -TERM $pid' TERM
if [ -f {run_dir}/config.yaml ]; then
  {resume} &
else
  {start} &
fi
pid=$!
while kill -0 $pid 2>/dev/null; do wait $pid; done
wait $pid; code=$?
mkdir -p {run_dir}
echo $code > {run_dir}/{exit_file}
if [ $code = 75 ] && [ $time_up = 1 ]; then
  {sbatch} > {job_file}
fi
exit $code
"""


def _queued(job_file: str) -> bool:
    try:
        with open(job_file) as fh:
            job = fh.read().strip().split(";")[0]
    except FileNotFoundError:
        return False
    out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    return out.returncode == 0 and bool(out.stdout.strip())


def _submit(todo: list[tuple[str, str, str, int]], args: argparse.Namespace) -> int:
    """Submit one batch job per config; Slurm schedules them."""
    q = shlex.quote
    failed = 0
    for name, config, run_dir, n in todo:
        job_file = os.path.join(args.out, f"{name}.job")
        if _queued(job_file):
            print(f"{name}: job {open(job_file).read().strip()} queued or running, skipped")
            continue
        script = os.path.join(args.out, f"{name}.sbatch")
        sbatch = ["sbatch", "--parsable", "--job-name", name, "--gres", f"gpu:{n}",
                  "--output", os.path.join(args.out, f"{name}.log"), "--open-mode", "append",
                  "--signal", f"B:USR1@{args.slurm_stop}", *shlex.split(args.sbatch), script]
        with open(script, "w") as fh:
            fh.write(BATCH.format(name=name, cwd=q(os.getcwd()), start=shlex.join(_command(config, run_dir, [], args, resume=False)),
                                  resume=shlex.join(_command(config, run_dir, [], args, resume=True)),
                                  run_dir=q(run_dir), exit_file=EXIT_FILE, sbatch=shlex.join(sbatch), job_file=q(job_file)))
        out = subprocess.run(sbatch, capture_output=True, text=True)
        if out.returncode:
            failed += 1
            print(f"{name}: sbatch failed: {out.stderr.strip()}", flush=True)
            continue
        with open(job_file, "w") as fh:
            fh.write(out.stdout.strip() + "\n")
        print(f"{name}: job {out.stdout.strip()} ({n} GPU{'s' if n > 1 else ''})", flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gyaradax datagen", description=__doc__.splitlines()[0])
    p.add_argument("configs", nargs="+", help="YAML configs, one run each, named after the file")
    p.add_argument("--out", required=True, help="directory of the run directories and logs")
    p.add_argument("--gpus", default=None, help="run here on these comma-separated GPU indices instead of submitting Slurm jobs; multi-GPU runs take aligned blocks of it")
    p.add_argument("--per-gpu", type=int, default=1, help="one-GPU runs that share a GPU at a time (default 1)")
    p.add_argument("--dataset", default=None, help="write each run's trajectory under this directory")
    p.add_argument("--args", default=None, help="extra `gyaradax run` arguments, e.g. '--stop-on-banding'")
    p.add_argument("--poll", type=float, default=10.0, help="seconds between checks (default 10)")
    p.add_argument("--sbatch", default="", metavar="ARGS",
                   help="Slurm jobs: extra sbatch arguments, e.g. '-p gpu --qos idle --time 24:00:00'")
    p.add_argument("--slurm-stop", type=int, default=900, metavar="SECONDS",
                   help="Slurm jobs: stop a run this long before the job's time limit and submit it again (default 900)")
    args = p.parse_args(argv)
    slurm = args.gpus is None
    if slurm and args.per_gpu != 1:
        p.error("--per-gpu needs --gpus; Slurm jobs have their own GPUs")

    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    gpus = [g.strip() for g in (args.gpus or "").split(",") if g.strip()]
    if args.dataset:
        bad = [m for c in args.configs if (m := run_id_problem(os.path.splitext(os.path.basename(c))[0], c))]
        if bad:
            p.error("trajectory names are run ids of the dataset: " + "; ".join(bad))
    todo = []
    for config in args.configs:
        name = os.path.splitext(os.path.basename(config))[0]
        run_dir = os.path.join(args.out, name)
        if _finished(run_dir):
            print(f"{name}: finished before, skipped")
            continue
        n = n_gpus(os.path.join(run_dir, "config.yaml") if os.path.isfile(os.path.join(run_dir, "config.yaml")) else config)
        if not slurm and n > len(gpus):
            p.error(f"{name} needs {n} GPUs, --gpus lists {len(gpus)}")
        todo.append((name, os.path.abspath(config), run_dir, n))
    if slurm:
        return _submit(todo, args)
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    running: dict[str, tuple[list[str], subprocess.Popen]] = {}
    failed = 0
    while todo or running:
        # in order; a run that does not fit yet lets smaller ones behind it use the free GPUs
        for item in list(todo):
            name, config, run_dir, n = item
            load: dict[str, int] = {}
            for d, _ in running.values():
                for g in d:
                    load[g] = load.get(g, 0) + (args.per_gpu if len(d) > 1 else 1)
            devices = _block(gpus, load, n, args.per_gpu)
            if devices is None:
                continue
            todo.remove(item)
            with open(os.path.join(args.out, f"{name}.log"), "a") as log:
                proc = subprocess.Popen(_command(config, run_dir, devices, args), stdout=log, stderr=subprocess.STDOUT, env=env)
            running[name] = (devices, proc)
            print(f"{name}: started on GPU {'+'.join(devices)}", flush=True)
        time.sleep(args.poll)
        for name, (_, proc) in list(running.items()):
            if (code := proc.poll()) is None:
                continue
            del running[name]
            run_dir = os.path.join(args.out, name)
            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, EXIT_FILE), "w") as fh:
                fh.write(f"{code}\n")
            failed += code != 0
            print(f"{name}: exit {code}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
