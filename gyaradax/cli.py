"""gyaradax command-line interface: ``run``, ``bench``, ``info``.

Run mode (adiabatic/kinetic), electromagnetic terms and velocity-space
sharding all come from the YAML config; flags only override it (docs: "Running
simulations").

JAX and gyaradax are imported inside the command handlers, not at module scope,
because ``CUDA_VISIBLE_DEVICES``/``XLA_FLAGS`` must be set before the backend
initialises.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Sequence, TypedDict, cast

if TYPE_CHECKING:
    from gyaradax.solver.prepare import PreparedSolver, SolverState

from omegaconf import DictConfig, OmegaConf

from gyaradax.core.runtime_config import configure_runtime_env, launched_processes, split_nodes

# ---------------------------------------------------------------------------
# config inspection (must stay JAX-free, runs before backend init)
# ---------------------------------------------------------------------------


class ConfigFacts(TypedDict):
    """What we can learn from a config without importing JAX."""

    adiabatic: bool
    nsp: int
    nvpar: int
    nmu: int
    n_gpus: int
    n_gpus_sp: int
    n_gpus_vp: int
    n_gpus_mu: int


def _peek_config(path: str) -> ConfigFacts:
    """Read the handful of switches needed to set up the process environment."""
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"{path} must contain a configuration mapping")
    grid = cfg.get("grid") or {}
    physics = cfg.get("physics") or {}
    shard = cfg.get("sharding") or {}
    adiabatic = bool(grid.get("adiabatic_electrons", True))
    mas = physics.get("mas", 1.0)
    nsp = 1 if adiabatic or not OmegaConf.is_list(mas) else len(mas)
    return {
        "adiabatic": adiabatic,
        "nsp": nsp,
        "nvpar": int(grid.get("nvpar", 0) or 0),
        "nmu": int(grid.get("nmu", 0) or 0),
        "n_gpus": int(shard.get("n_gpus", 0) or 0),
        "n_gpus_sp": int(shard.get("n_gpus_sp", 1)),
        "n_gpus_vp": int(shard.get("n_gpus_vp", 1)),
        "n_gpus_mu": int(shard.get("n_gpus_mu", 1)),
    }


def _auto_mesh(n_devices: int, facts: ConfigFacts) -> tuple[int, int, int]:
    """Split ``n_devices`` over (species, vpar, mu): species first, then mu, then vpar.

    vpar takes what is left and keeps at least two vpar points per shard.
    """
    if facts["nvpar"] <= 0 or facts["nmu"] <= 0:
        raise SystemExit(
            "error: automatic sharding needs grid.nvpar and grid.nmu in the config; "
            "set --n-gpus-sp/--n-gpus-vp/--n-gpus-mu instead"
        )
    sp = math.gcd(n_devices, facts["nsp"])
    mu = math.gcd(n_devices // sp, facts["nmu"])
    vp = n_devices // (sp * mu)
    if facts["nvpar"] % vp or facts["nvpar"] // vp < 2:
        raise SystemExit(
            f"error: cannot split {n_devices} GPUs over species ({facts['nsp']}), "
            f"mu ({facts['nmu']}) and vpar ({facts['nvpar']}); choose a GPU count that "
            "divides nsp * nmu * nvpar / 2"
        )
    return sp, vp, mu


def _visible_gpus(args: argparse.Namespace) -> int | None:
    """GPUs the run will see, when known without initialising JAX."""
    listed = args.device_list or os.environ.get("CUDA_VISIBLE_DEVICES")
    if not listed:
        return None
    return len([d for d in listed.split(",") if d.strip()])


def _mesh_request(args: argparse.Namespace, facts: ConfigFacts) -> tuple[int, int, int]:
    """Resolve the device mesh (species, vpar, mu).

    Precedence: per-axis flags (each overrides the config's value) > ``--n-gpus``
    (automatic layout) > the config's per-axis ``sharding`` > its ``n_gpus`` >
    a multi-GPU ``--device-list`` (automatic layout over the listed GPUs).
    """
    axis_flags = (args.n_gpus_sp, args.n_gpus_vp, args.n_gpus_mu)
    config_axes = (facts["n_gpus_sp"], facts["n_gpus_vp"], facts["n_gpus_mu"])
    if any(axis_flags):
        return cast(
            tuple[int, int, int], tuple(f if f else c for f, c in zip(axis_flags, config_axes))
        )
    if getattr(args, "n_gpus", 0):
        return _auto_mesh(args.n_gpus, facts)
    if math.prod(config_axes) > 1:
        return config_axes
    if facts["n_gpus"] > 1:
        return _auto_mesh(facts["n_gpus"], facts)
    n_listed = len([d for d in (args.device_list or "").split(",") if d.strip()])
    if n_listed > 1:
        return _auto_mesh(n_listed, facts)
    return 1, 1, 1


def _check_mesh(
    mesh: tuple[int, int, int], facts: ConfigFacts, visible: int | None, nodes: int = 1
) -> None:
    """Fail early, with the fix, when a mesh cannot shard the grid or the GPUs are missing."""
    sp, vp, mu = mesh
    n = sp * vp * mu
    problems = []
    if facts["nsp"] % sp:
        problems.append(f"n_gpus_sp={sp} does not divide the {facts['nsp']} species")
    if facts["nmu"] and facts["nmu"] % mu:
        problems.append(f"n_gpus_mu={mu} does not divide nmu={facts['nmu']}")
    if facts["nvpar"] and vp > 1 and (facts["nvpar"] % vp or facts["nvpar"] // vp < 2):
        problems.append(
            f"n_gpus_vp={vp} must divide nvpar={facts['nvpar']} and leave >= 2 vpar points per GPU"
        )
    if visible is not None and n > visible * nodes:
        found = visible * nodes
        problems.append(
            f"the mesh needs {n} GPUs but only {found} {'is' if found == 1 else 'are'} visible"
        )
    try:
        split_nodes(mesh, nodes)
    except ValueError as exc:
        problems.append(str(exc))
    if problems:
        hint = ""
        if n > 1 and facts["nvpar"] and facts["nmu"]:
            try:
                hint = f" (e.g. --n-gpus {n} picks sp, vp, mu = {_auto_mesh(n, facts)})"
            except SystemExit:
                pass
        raise SystemExit("error: " + "; ".join(problems) + hint)


def _configure_env(args: argparse.Namespace, facts_list: Sequence[ConfigFacts]) -> tuple[int, ...]:
    """Set device visibility and XLA flags before JAX initialises its backend.

    A mesh that needs more GPUs than this process sees spans all processes of the
    launch. Only process 0 then prints.
    """
    meshes = [_mesh_request(args, f) for f in facts_list]
    mesh = max(meshes, key=lambda m: m[0] * m[1] * m[2])
    n_devices = mesh[0] * mesh[1] * mesh[2]
    visible = _visible_gpus(args)
    nodes = launched_processes() if visible is not None and n_devices > visible else 1
    for m, f in zip(meshes, facts_list):
        _check_mesh(m, f, visible, nodes)

    if n_devices > 1 and args.device is not None and args.device >= 0:
        raise SystemExit(
            f"error: --device {args.device} pins a single GPU but the requested mesh needs "
            f"{n_devices}. Drop --device, or use --device-list."
        )

    if getattr(args, "mem_fraction", None):
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_fraction)
    configure_runtime_env(
        device=args.device if args.device is not None else -1,
        device_list=args.device_list,
        n_gpus_sp=mesh[0],
        n_gpus_vp=mesh[1],
        n_gpus_mu=mesh[2],
    )
    if nodes > 1:
        from gyaradax import sharding

        sharding.initialize()
        if not sharding.is_writer():
            sys.stdout = open(os.devnull, "w")
    return mesh


# ---------------------------------------------------------------------------
# run setup
# ---------------------------------------------------------------------------


class RunSetup(TypedDict):
    solver: PreparedSolver
    initial: SolverState
    output_dir: str
    n_steps: int
    block_size: int
    snapshot_every: int
    save_dumps: bool
    previous_snapshot: str | None
    stale: list[str]
    name: str
    data_dir: str | None
    config_path: str
    effective_config: Any
    resumed_from: str | None
    start_step: int
    telemetry: bool
    profile: bool


def _resolve_config(path: str) -> tuple[str, str | None]:
    """A run directory stands for its dumped ``config.yaml`` and is resumed in place."""
    if os.path.isdir(path):
        config = os.path.join(path, "config.yaml")
        if not os.path.isfile(config):
            raise SystemExit(f"error: {path} is a directory without a config.yaml to resume from")
        return config, path
    return path, None


def _snapshots(run_dir: str) -> dict[int, str]:
    steps = {}
    for path in glob.glob(os.path.join(run_dir, "step_*.npz")):
        m = re.search(r"step_(\d+)\.npz$", path)
        if m:
            steps[int(m.group(1))] = path
    return steps


def _in_dir(path: str, directory: str) -> bool:
    return os.path.abspath(os.path.dirname(path)) == os.path.abspath(directory)


_RUN_OUTPUTS = (
    "fluxes.npz",
    "fluxes_em.npz",
    "kxspec.npz",
    "kyspec.npz",
    "growth.npz",
    "dt_history.npz",
    "run_info.jsonl",
    "telemetry.jsonl",
    "profile",
    "profile_summary.json",
    "DIVERGED",
)


def _foreign_outputs(output_dir: str, snapshot: str | None, start_step: int) -> list[str]:
    """Files in ``output_dir`` that do not belong to the trajectory this run continues."""
    snapshots = _snapshots(output_dir)
    if snapshot is not None and _in_dir(snapshot, output_dir):
        return [path for step, path in sorted(snapshots.items()) if step > start_step]
    run_files = [os.path.join(output_dir, name) for name in _RUN_OUTPUTS]
    return [*snapshots.values(), *(p for p in run_files if os.path.exists(p))]


def _confirm(question: str) -> bool:
    try:
        interactive = sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        interactive = False
    if not interactive:
        print(f"{question} [y/N] n (not interactive)")
        return False
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _find_k_file(data_dir: str | None, resume_from: str | None = None) -> str | None:
    """Return a K-dump to resume from, or None to cold-start."""
    from gyaradax.io.gkw import K_files

    if not data_dir:
        return None
    if resume_from:
        for candidate in (resume_from, f"K{resume_from}"):
            path = os.path.join(data_dir, candidate)
            if os.path.exists(path):
                return path
        print(f"  warning: resume file '{resume_from}' not found in {data_dir}")
        return None
    ks = K_files(data_dir)
    if ks:
        return os.path.join(data_dir, ks[0])
    k01 = os.path.join(data_dir, "K01")
    return k01 if os.path.exists(k01) else None


def _setup_run(config_path: str, args: argparse.Namespace, run_dir: str | None = None) -> RunSetup:
    """Prepare the solver, initial state and output settings for one config.

    ``run_dir`` (a previous run's directory) resumes from its latest
    ``step_*.npz`` snapshot and keeps writing into it.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from gyaradax import load_config
    from gyaradax import sharding as _sharding
    from gyaradax.core.params import gkparams_from_config
    from gyaradax.core.state import GKState
    from gyaradax.geometry import compute_geometry_from_config
    from gyaradax.io.gkw import dump_scalar, load_geometry, load_gkw_table
    from gyaradax.solver.prepare import SolverState, prepare_solver

    cfg = load_config(config_path)
    resume_snapshot = args.resume_from and args.resume_from.endswith(".npz")
    if not args.from_scratch and (run_dir is not None or resume_snapshot):
        if not cfg.solver.get("parallel_closure"):
            raise SystemExit(
                f"error: cannot resume without solver.parallel_closure in {config_path}. "
                "Set it to the stencil used for the original run."
            )
        for key, hint in (
            ("sbp_disp", "Older runs used disp_par with the same scaling (1.0 if unset). Remove disp_par."),
            ("sbp_origin", "Older runs used frozen if unset."),
        ):
            if cfg.solver.parallel_closure != "native" and cfg.solver.get(key) is None:
                raise SystemExit(
                    f"error: cannot resume an SBP run without solver.{key} in {config_path}. "
                    f"Set it to the value of the original run. {hint}"
                )
    facts = _peek_config(config_path)
    # a named-but-missing reference dir should not fail the run
    data_dir = getattr(cfg.run, "data_dir", None)
    if data_dir and not os.path.isdir(data_dir):
        print(f"  note: data_dir '{data_dir}' not found — computing geometry, no reference report")
        data_dir = None
    name = cfg.run.name
    kinetic = not facts["adiabatic"]

    output_dir: str = (
        args.output_dir or run_dir or f"outputs_{'kinetic' if kinetic else 'adiabatic'}_{name}"
    )

    overrides = {
        key: value for key, value in {
            "mixed_precision": (not args.dp) if args.mp or args.dp else None,
            "backend": args.backend,
            "fused_linear": args.fused_linear or None,
            "fused_bracket": args.fused_bracket or None,
            "linear_arith": args.linear_arith,
        }.items() if value is not None
    }
    sp, vp, mu = _mesh_request(args, facts)
    overrides["n_gpus_sp"], overrides["n_gpus_vp"], overrides["n_gpus_mu"] = sp, vp, mu
    params = gkparams_from_config(cfg, **overrides)

    if data_dir and os.path.exists(os.path.join(str(data_dir), "geom.dat")):
        geometry = cast(dict[str, Any], load_geometry(data_dir))
    else:
        geometry = cast(dict[str, Any], compute_geometry_from_config(cfg))

    snapshot = None
    rolling = False
    if not args.from_scratch:
        if resume_snapshot:
            snapshot = args.resume_from
        elif run_dir is not None and not args.resume_from:
            steps = _snapshots(run_dir)
            snapshot = steps[max(steps)] if steps else None
            rolling = snapshot is not None
    k_path = None
    if not args.from_scratch and snapshot is None:
        k_path = _find_k_file(data_dir, args.resume_from)

    if snapshot is not None and not os.path.isfile(snapshot):
        raise SystemExit(f"error: snapshot {snapshot} not found")
    if k_path is not None:
        actual_dt = dump_scalar(k_path + ".dat", "DTIM", default=0.0)
        if 0 < actual_dt < params.dt:
            params = replace(params, dt=actual_dt)

    solver = prepare_solver(geometry, params)
    match snapshot, k_path:
        case str(path), None:
            with np.load(path) as ck:
                raw = ck["df"]
                if raw.shape != solver.shape:
                    raise SystemExit(
                        f"error: snapshot df shape {raw.shape} does not match the grid {solver.shape}"
                    )
                df = _sharding.shard_df(raw.astype(np.complex128, copy=False), solver.ops.mesh, solver.grid)
                if "window_elapsed" not in ck:
                    raise SystemExit(f"error: snapshot {path} lacks growth window time (window_elapsed)")
                if "next_dt" not in ck:
                    raise SystemExit(f"error: snapshot {path} lacks the next timestep (next_dt)")
                state = GKState(
                    time=jnp.asarray(ck["time"], dtype=jnp.float64),
                    step=jnp.asarray(ck["step"], dtype=jnp.int32),
                    accumulated_norm_factor=jnp.asarray(ck["accumulated_norm_factor"], dtype=jnp.float64),
                    window_start_amp=jnp.asarray(ck["window_start_amp"], dtype=jnp.float64),
                    window_elapsed=jnp.asarray(ck["window_elapsed"], dtype=jnp.float64),
                    last_growth_rate=jnp.asarray(ck["last_growth_rate"], dtype=jnp.float64),
                    next_dt=jnp.asarray(ck["next_dt"], dtype=jnp.float64),
                )
            if solver.ops.mesh is not None:
                replicated = jax.sharding.NamedSharding(solver.ops.mesh, jax.sharding.PartitionSpec())
                state = jax.device_put(state, replicated)
            initial = SolverState(jnp.asarray(df), state)
            print(f"  resumed from {path} (step {int(state.step)}, t={float(state.time):.4f})")
        case None, str(path):
            initial = solver.load_gkw(path)
            print(
                f"  resumed from {os.path.basename(path)} "
                f"(t={float(initial.time_state.time):.4f}, dt={float(params.dt):.4e})"
            )
        case None, None:
            initial = solver.initialize()
        case _:
            raise ValueError("Choose only one restart source")
    state = initial.time_state

    stale = _foreign_outputs(output_dir, snapshot, int(state.step)) if args.command == "run" else []
    if stale and not args.overwrite:
        names = sorted(os.path.basename(p) for p in stale)
        listed = ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")
        own = snapshot is not None and _in_dir(snapshot, output_dir)
        what = "snapshots past the resumed step" if own else "the outputs of another run"
        raise SystemExit(
            f"error: {output_dir} holds {what} ({listed}); resume it with "
            f"`gyaradax run {output_dir}`, write elsewhere with --output-dir, or pass "
            "--overwrite to replace them"
        )

    if not (params.adaptive_dt and params.non_linear):
        from gyaradax.solver.cfl import estimate_linear_timestep

        dt_lin = float(estimate_linear_timestep(solver.pre, params=params))
        if dt_lin < params.dt:
            print(
                f"  linear timestep automatically reduced: dt {params.dt:.4e} -> {dt_lin:.4e} "
                "(linear stability estimate)"
            )
            params = replace(params, dt=dt_lin)
            solver = replace(solver, params=params)

    # checkpoint cadence: --block-size > run.block_size > config's dump_interval x naverage
    run_block = int(getattr(cfg.run, "block_size", 0) or 0)
    if args.block_size:
        block_size = args.block_size
    elif run_block:
        block_size = run_block
    else:
        dump_interval = int(getattr(cfg.solver, "dump_interval", 0) or 0)
        block_size = dump_interval * params.naverage if dump_interval else 120

    # steps: --n-steps more > --n-blocks > up to solver.n_steps (resumed) > solver.n_steps > heuristic
    start_step = int(state.step)
    cfg_steps = int(getattr(cfg.solver, "n_steps", 0) or 0)
    if args.n_steps:
        n_steps = args.n_steps
    elif args.n_blocks:
        n_steps = args.n_blocks * block_size
    elif snapshot is not None and cfg_steps:
        n_steps = max(cfg_steps - start_step, 0)
    elif cfg_steps:
        n_steps = cfg_steps
    elif kinetic and data_dir:
        try:
            ref_times = load_gkw_table(os.path.join(data_dir, "time.dat"))[:, 0]
            n_steps = max(block_size, int((ref_times[-1] - float(state.time)) / params.dt))
        except (FileNotFoundError, OSError):
            n_steps = 100 * block_size
    else:
        n_steps = 265 * block_size

    # a run shorter than the checkpoint interval is one block
    saved_block_size = block_size
    if 0 < n_steps < block_size:
        print(f"  note: checkpoint interval {block_size} > n_steps {n_steps}; this run is one block")
        if _confirm(
            f"  keep {n_steps} as the checkpoint interval when this run is resumed "
            f"(diagnostics and a snapshot every {n_steps} steps)?"
        ):
            saved_block_size = n_steps
        block_size = n_steps

    # restart snapshot every k blocks (and after the last): --snapshot-every > run.snapshot_every
    snapshot_every = int(
        getattr(args, "snapshot_every", 0) or getattr(cfg.run, "snapshot_every", 0) or 1
    )
    archived = bool(getattr(cfg.run, "save_dumps", False))
    save_dumps = archived if args.save_dumps is None else bool(args.save_dumps)
    # the rolling restart file this run continues from goes once a newer one exists
    keep = archived or save_dumps or not rolling or not _in_dir(cast(str, snapshot), output_dir)
    previous_snapshot = None if keep else snapshot

    return {
        "solver": solver,
        "initial": initial,
        "output_dir": output_dir,
        "n_steps": n_steps,
        "block_size": block_size,
        "snapshot_every": snapshot_every,
        "save_dumps": save_dumps,
        "previous_snapshot": previous_snapshot,
        "stale": stale,
        "name": name,
        "data_dir": data_dir,
        "config_path": config_path,
        "effective_config": _effective_config(
            cfg, params, start_step + n_steps, saved_block_size, snapshot_every, save_dumps
        ),
        "resumed_from": snapshot or k_path,
        "start_step": start_step,
        "telemetry": _debug_flag(cfg, args, "telemetry"),
        "profile": _debug_flag(cfg, args, "profile"),
    }


def _debug_flag(cfg: Any, args: argparse.Namespace, name: str) -> bool:
    debug_cfg = cfg.get("debug") or {}
    return bool(getattr(args, name, False) or getattr(args, "debug", False) or debug_cfg.get(name, False))


def _effective_config(
    cfg: Any,
    params: Any,
    target_step: int,
    block_size: int,
    snapshot_every: int,
    save_dumps: bool,
) -> Any:
    """The config with the command-line choices folded in, so the run directory reproduces it."""
    eff = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(eff, DictConfig)
    strength = "disp_par" if params.parallel_closure == "native" else "sbp_disp"
    for key, value in (
        ("solver.backend", params.backend),
        ("solver.parallel_closure", params.parallel_closure),
        ("solver.sbp_damping", params.sbp_damping),
        (f"solver.{strength}", float(params.numerics.parallel_disp)),
        ("solver.mixed_precision", bool(params.mixed_precision)),
        ("solver.fused_linear", bool(params.fused_linear)),
        ("solver.fused_bracket", bool(params.fused_bracket)),
        ("solver.linear_arith", params.linear_arith),
        ("solver.dt", float(params.dt)),
        ("solver.n_steps", int(target_step)),
        ("run.block_size", int(block_size)),
        ("run.snapshot_every", int(snapshot_every)),
        ("run.save_dumps", bool(save_dumps)),
    ):
        OmegaConf.update(eff, key, value, force_add=True)
    if params.parallel_closure != "native":
        eff.solver.sbp_origin = params.numerics.parallel.origin.value
    mesh = (params.n_gpus_sp, params.n_gpus_vp, params.n_gpus_mu)
    if "sharding" in eff or math.prod(mesh) > 1:
        eff.sharding = {"n_gpus_sp": mesh[0], "n_gpus_vp": mesh[1], "n_gpus_mu": mesh[2]}
    return eff


def _write_run_record(setup: RunSetup) -> None:
    """config.yaml and geometry.pkl for the run, and one line per invocation in run_info.jsonl."""
    import socket

    import jax

    from gyaradax.diagnostics.telemetry import _git_revision
    from gyaradax.io.rundir import save_run_metadata

    out = setup["output_dir"]
    save_run_metadata(out, setup["effective_config"], setup["solver"].geometry)
    params = setup["solver"].params
    record = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "argv": sys.argv,
        "gyaradax": _git_revision(),
        "config": os.path.abspath(setup["config_path"]),
        "resumed_from": setup["resumed_from"],
        "start_step": setup["start_step"],
        "target_step": setup["start_step"] + setup["n_steps"],
        "backend": setup["solver"].plan.backend.value,
        "execution_plan": str(setup["solver"].plan),
        "mesh": [params.n_gpus_sp, params.n_gpus_vp, params.n_gpus_mu],
        "nodes": jax.process_count(),
    }
    with open(os.path.join(out, "run_info.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _describe(setup: RunSetup, config_path: str) -> None:
    """Print a one-screen summary of what is about to run."""
    import jax

    from gyaradax.io.rundir import print_params

    params = setup["solver"].params
    mode = "adiabatic" if params.adiabatic_electrons else "kinetic"
    em = [n for n, on in (("A_par", params.nlapar), ("B_par", params.nlbpar)) if on]
    mesh = setup["solver"].ops.mesh

    print("=" * 88)
    print(f"{mode}{' + EM(' + '+'.join(em) + ')' if em else ''}: {setup['name']} ({config_path})")
    print("=" * 88)
    print_params(params, setup["solver"].geometry, grid_shape=setup["initial"].df.shape)
    print(f"  {setup['solver'].plan}")
    if mesh is not None:
        shape = setup["initial"].df.shape
        axes: tuple[int, ...] = (params.n_gpus_vp, params.n_gpus_mu)
        if len(shape) == 6:
            axes = (params.n_gpus_sp,) + axes
        local = tuple(n // k for n, k in zip(shape, axes)) + tuple(shape[len(axes) :])
        gib = math.prod(local) * 16 / 2**30
        print(
            f"  sharding: sp={params.n_gpus_sp} vp={params.n_gpus_vp} mu={params.n_gpus_mu} "
            f"over {math.prod(mesh.devices.shape)} device(s) on "
            f"{jax.process_count()} node(s); df block {local} ({gib:.2f} GiB) per device"
        )
    else:
        print(f"  sharding: none (single device {jax.devices()[0]})")
    every = setup["snapshot_every"]
    print(
        f"  n_steps={setup['n_steps']}, checkpoint_interval={setup['block_size']}, "
        f"snapshot every {every} block{'s' if every > 1 else ''}"
    )
    print(f"  output: {setup['output_dir']}")
    debug = [n for n in ("telemetry", "profile") if setup[n]]
    if debug:
        print(f"  debug: {', '.join(debug)} (written to the output directory)")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _resolve_args(args: argparse.Namespace) -> list[str | None]:
    """Replace run directories among ``args.configs`` by their config; return the run dirs."""
    resolved = [_resolve_config(p) for p in args.configs]
    args.configs = [c for c, _ in resolved]
    return [d for _, d in resolved]


def _cmd_run(args: argparse.Namespace) -> int:
    run_dirs = _resolve_args(args)
    facts = [_peek_config(p) for p in args.configs]
    _configure_env(args, facts)

    if len(args.configs) > 1:
        return _run_batched(args, run_dirs)
    return _run_single(args, args.configs[0], run_dirs[0])


def _run_telemetry(setup: RunSetup) -> Any:
    if not setup["telemetry"]:
        return None
    import jax

    from gyaradax.diagnostics.telemetry import RunTelemetry

    params = setup["solver"].params
    mesh = setup["solver"].ops.mesh
    devices = list(mesh.local_devices) if mesh is not None else [jax.devices()[0]]
    return RunTelemetry(
        setup["output_dir"],
        {
            "config": os.path.abspath(setup["config_path"]),
            "resumed_from": setup["resumed_from"],
            "grid": list(setup["initial"].df.shape),
            "backend": setup["solver"].plan.backend.value,
            "execution_plan": str(setup["solver"].plan),
            "bracket": str(setup["solver"].plan.bracket),
            "mixed_precision": bool(params.mixed_precision),
            "fused_linear": bool(params.fused_linear),
            "fused_bracket": bool(params.fused_bracket),
            "linear_arith": setup["solver"].plan.precision.value,
            "mesh": [params.n_gpus_sp, params.n_gpus_vp, params.n_gpus_mu],
            "nodes": jax.process_count(),
            "start_step": setup["start_step"],
            "n_steps": setup["n_steps"],
            "block_size": setup["block_size"],
            "snapshot_every": setup["snapshot_every"],
        },
        devices,
    )


def _start_run(setup: RunSetup) -> Any:
    from jax.experimental.multihost_utils import sync_global_devices

    from gyaradax.sharding import is_writer

    # process 0 changes the directory only after the others have read it
    sync_global_devices("run directory read")
    if not is_writer():
        return None
    for path in setup["stale"]:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    _write_run_record(setup)
    marker = os.path.join(setup["output_dir"], "DIVERGED")
    if os.path.exists(marker):
        os.remove(marker)
    return _run_telemetry(setup)


def _finish_run(setup: RunSetup) -> int:
    """Reference report; exit code 2 when the run diverged."""
    from gyaradax.sharding import agree, is_writer

    print(f"output: {setup['output_dir']}")
    if setup["data_dir"] and is_writer():
        _report(setup["output_dir"], setup["data_dir"], setup["name"], not setup["solver"].params.adiabatic_electrons)
    if agree(os.path.exists(os.path.join(setup["output_dir"], "DIVERGED"))):
        print("exit 2: run diverged (see DIVERGED marker)")
        return 2
    return 0


def _nothing_to_run(setup: RunSetup) -> None:
    print(
        f"\nnothing to run ({setup['name']}): step {setup['start_step']} already reaches "
        "solver.n_steps; pass --n-steps N to continue N more steps."
    )


def _run_single(args: argparse.Namespace, config_path: str, run_dir: str | None) -> int:
    import jax

    from gyaradax.solver.driver import gksimulate

    setup = _setup_run(config_path, args, run_dir=run_dir)
    _describe(setup, config_path)
    if args.dry_run:
        print("\ndry run: setup complete, not stepping.")
        return 0
    if setup["n_steps"] <= 0:
        _nothing_to_run(setup)
        return 0

    telemetry = _start_run(setup)
    t0 = time.time()
    gksimulate(
        setup["solver"],
        setup["initial"],
        setup["n_steps"],
        output_dir=setup["output_dir"],
        checkpoint_interval=setup["block_size"],
        save_snapshots=setup["save_dumps"],
        stop_on_nan=args.stop_on_nan,
        snapshot_f32=(args.snapshot_dtype == "c64"),
        keep_latest_snapshot=True,
        snapshot_every=setup["snapshot_every"],
        previous_snapshot=setup["previous_snapshot"],
        telemetry=telemetry,
        profile=setup["profile"],
    )
    jax.effects_barrier()
    runtime = time.time() - t0
    print(f"\ncompleted in {runtime:.1f}s ({setup['n_steps'] / runtime:.1f} steps/s)")
    return _finish_run(setup)


def _batch_mismatch(setups: list[RunSetup]) -> str | None:
    """Why the configs cannot share one vmapped solve, or None."""
    import jax
    import numpy as np

    if any(s["solver"].ops.mesh is not None for s in setups):
        return "sharded runs are not batched"

    def layout(tree: Any) -> Any:
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        return treedef, [np.shape(x) for x in leaves]

    for key, what in (
        ("start_step", "start steps"),
        ("n_steps", "step counts"),
        ("block_size", "block sizes"),
        ("snapshot_every", "snapshot cadences"),
        ("save_dumps", "snapshot archiving"),
    ):
        if len({s[key] for s in setups}) > 1:
            return f"{what} differ"
    if any(s["solver"].plan != setups[0]["solver"].plan for s in setups[1:]):
        return "execution plans differ"
    for key, what in (
        ("params", "static parameters"),
        ("geometry", "geometries"),
        ("pre", "precomputed coefficients"),
    ):
        first = layout(getattr(setups[0]["solver"], key))
        if any(layout(getattr(s["solver"], key)) != first for s in setups[1:]):
            return f"{what} differ"
    return None


def _run_batched(args: argparse.Namespace, run_dirs: list[str | None]) -> int:
    """vmap several same-grid configs over a batch axis; each writes its own run directory."""
    import jax
    import jax.numpy as jnp

    from gyaradax.solver.driver import gksimulate_batched

    def member_args(path: str) -> argparse.Namespace:
        # --output-dir names the parent of the members' run directories
        if not args.output_dir:
            return args
        name = OmegaConf.load(path).run.name
        return argparse.Namespace(**{**vars(args), "output_dir": os.path.join(args.output_dir, name)})

    setups = [_setup_run(p, member_args(p), run_dir=d) for p, d in zip(args.configs, run_dirs)]
    outs = [os.path.abspath(s["output_dir"]) for s in setups]
    if len(set(outs)) < len(outs):
        raise SystemExit("error: batched configs would share an output directory; give them distinct run.name")

    reason = _batch_mismatch(setups)
    if reason is not None:
        print(f"{reason}, running the configs one after another")
        del setups
        return max(_run_single(member_args(p), p, d) for p, d in zip(args.configs, run_dirs))

    names = [s["name"] for s in setups]
    print("=" * 88)
    print(f"batched: {len(setups)} configs ({', '.join(names)})")
    print("=" * 88)
    _describe(setups[0], args.configs[0])
    for s in setups[1:]:
        print(f"  output: {s['output_dir']} ({s['name']})")
    if args.dry_run:
        print("\ndry run: setup complete, not stepping.")
        return 0
    if setups[0]["n_steps"] <= 0:
        for s in setups:
            _nothing_to_run(s)
        return 0

    def _stack(trees: list[Any]) -> Any:
        leaves = [jax.tree_util.tree_leaves(t) for t in trees]
        return jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(trees[0]), [jnp.stack(g) for g in zip(*leaves)]
        )

    telemetries = [_start_run(s) for s in setups]
    t0 = time.time()
    gksimulate_batched(
        jnp.stack([s["initial"].df for s in setups]),
        _stack([s["solver"].geometry for s in setups]),
        _stack([s["solver"].params for s in setups]),
        _stack([s["initial"].time_state for s in setups]),
        setups[0]["n_steps"],
        ops_batch=_stack([s["solver"].ops for s in setups]),
        plan=setups[0]["solver"].plan,
        output_dirs=[s["output_dir"] for s in setups],
        labels=names,
        previous_snapshots=[s["previous_snapshot"] for s in setups],
        telemetries=telemetries,
        checkpoint_interval=setups[0]["block_size"],
        save_snapshots=setups[0]["save_dumps"],
        stop_on_nan=args.stop_on_nan,
        snapshot_f32=(args.snapshot_dtype == "c64"),
        keep_latest_snapshot=True,
        snapshot_every=setups[0]["snapshot_every"],
        profile=any(s["profile"] for s in setups),
    )
    jax.effects_barrier()
    runtime = time.time() - t0
    n_steps = setups[0]["n_steps"]
    print(f"\ncompleted {len(setups)} configs in {runtime:.1f}s ({n_steps / runtime:.1f} steps/s)")
    return max(_finish_run(s) for s in setups)


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run a solver or component benchmark from the same prepared configuration."""
    if len(args.configs) != 1:
        raise SystemExit("bench requires one config per measurement")
    if args.steps is None:
        args.steps = 1 if args.component else 100
    if args.steps < 1 or args.blocks < 1 or not math.isfinite(args.rtol) or args.rtol < 0:
        raise SystemExit("steps and blocks must be positive and rtol finite and nonnegative")
    if (args.write_baselines or args.check_baselines) and not args.component:
        raise SystemExit("baseline files require --component")
    if args.component and args.profile:
        raise SystemExit("--profile requires a solver benchmark")
    if args.gkw_dir and not args.report:
        raise SystemExit("--gkw-dir requires --report")
    _resolve_args(args)
    _configure_env(args, [_peek_config(args.configs[0])])

    import jax

    from gyaradax.diagnostics.benchmark import benchmark_components, gkw_timings
    from gyaradax.diagnostics.telemetry import _git_revision, device_memory
    from gyaradax.sharding import is_writer

    if args.component and jax.process_count() > 1:
        raise SystemExit("--component runs on one node")
    reference = gkw_timings(args.gkw_dir) if args.gkw_dir else None
    args.from_scratch = True
    start = time.perf_counter()
    setup = _setup_run(args.configs[0], args)
    solver, state = setup["solver"], setup["initial"]
    jax.block_until_ready((solver.ops, state))
    setup_s = time.perf_counter() - start
    _describe(setup, args.configs[0])
    mesh = solver.ops.mesh
    devices = list(mesh.local_devices) if mesh is not None else [jax.devices()[0]]
    if args.component:
        results = {"components": benchmark_components(solver, state, args)}
    else:
        results = _bench_solver(args, solver, state)

    memory = device_memory(devices)
    peak = max(memory["process_peak_gib"])
    print(f"  VRAM/device : {peak:.2f} GiB peak since start (busiest of {len(devices)} device(s))")
    if args.report and is_writer():
        results.update(
            revision=_git_revision(), jax=jax.__version__, setup_s=setup_s,
            backend=type(solver.ops).__name__, devices=[d.device_kind for d in devices],
            memory=memory, config=OmegaConf.to_container(setup["effective_config"], resolve=True),
        )
        if reference:
            results["gkw"] = reference
        with open(args.report, "w") as stream:
            json.dump(results, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return 0


def _bench_solver(args, solver, state):
    import jax
    import numpy as np

    from gyaradax.diagnostics.telemetry import profile_block

    print(f"\nwarmup (compilation) — {args.steps} steps x {args.blocks} blocks")
    w0 = time.perf_counter()
    warmup = solver.run(state, steps=args.steps)
    jax.block_until_ready(warmup.state.df)
    warmup_s = time.perf_counter() - w0
    print(f"warmup: {warmup_s:.2f}s")
    del warmup

    times = []
    for i in range(args.blocks):
        t0 = time.perf_counter()
        state = solver.run(state, steps=args.steps).state
        jax.block_until_ready(state.df)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(
            f"  block {i + 1}/{args.blocks}: {dt:.3f}s "
            f"({args.steps / dt:.2f} steps/s, {dt * 1000 / args.steps:.2f} ms/step)"
        )

    # first block carries lazy-init overhead; report the steady-state median
    steady = args.steps / float(np.median(times[1:] if len(times) > 1 else times))
    print("\n" + "=" * 60)
    print(f"  steady-state: {steady:.2f} steps/s ({1000 / steady:.2f} ms/step)")
    print("=" * 60)
    if args.profile:
        import tempfile

        out = args.output_dir or tempfile.mkdtemp(prefix="gyaradax_profile_")
        with profile_block(out, args.steps, int(state.time_state.step)):
            state = solver.run(state, steps=args.steps).state
            jax.block_until_ready(state.df)
    return dict(steps_per_block=args.steps, warmup_s=warmup_s, block_s=times, steps_per_s=steady)


def _cmd_convert(args: argparse.Namespace) -> int:
    """Write a gyaradax YAML config for a GKW run directory."""
    from gyaradax.io.gkw import gkw_to_yaml

    try:
        gkw_to_yaml(args.gkw_dir, args.output)
    except FileNotFoundError as exc:
        print(f"error: {exc}")
        return 1
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    configure_runtime_env(device=-1, device_list=args.device_list)

    from importlib.metadata import version

    import jax

    import gyaradax
    from gyaradax.backends.cuda import library

    print(f"gyaradax   : {getattr(gyaradax, '__version__', 'dev')} ({os.path.dirname(gyaradax.__file__)})")
    print(f"python     : {sys.version.split()[0]} ({sys.executable})")
    print(f"jax/jaxlib : {jax.__version__} / {version('jaxlib')}")
    try:
        devices = jax.devices()
    except RuntimeError as exc:
        print(f"devices    : UNAVAILABLE — {exc}")
        return 1
    print(f"devices    : {len(devices)} x {devices[0].device_kind if devices else 'none'}")
    for d in devices:
        print(f"             [{d.id}] {d}")
    try:
        cuda_ok = library.is_available()
    except Exception as exc:  # pragma: no cover - diagnostic path
        cuda_ok = False
        print(f"cuda kernels: error — {exc}")
    print(f"cuda backend: {'available' if cuda_ok else 'not available (JAX backend only)'}")
    print(f"lib path    : {library.LIB_PATH} ({'present' if library.LIB_PATH.exists() else 'missing'})")
    if cuda_ok:
        library.register_ffi()
        archs, mixed = library.cufftdx_build(False)
        _, fp64 = library.cufftdx_build(True)
        sms = ", ".join(str(a // 10) for a in archs)
        print(f"bracket     : cuFFTDx rows, cuFFT columns (SM {sms})")
        for label, sizes in (("mixed", mixed), ("fp64", fp64)):
            cover = f"nky <= {(max(sizes) + 2) // 3}" if sizes else "none on this GPU"
            print(f"{label:<5} rows  : {', '.join(map(str, sizes))} ({cover})")
    nccl = importlib.util.find_spec("nvidia.nccl") is not None
    missing = "missing — multi-GPU needs nvidia-nccl-cu13 (cuda13 extra)"
    print(f"nccl        : {'found' if nccl else missing}")
    if len(devices) > 1:
        print(f"multi-GPU   : run with --n-gpus {len(devices)} (layout chosen from the grid)")
    return 0


def _report(output_dir: str, data_dir: str, name: str, kinetic: bool) -> None:
    """Compare time-averaged fluxes against a GKW reference directory."""
    import numpy as np

    from gyaradax.io.gkw import load_gkw_table
    from gyaradax.io.rundir import load_run

    run = load_run(output_dir, fields=("fluxes",))
    if "fluxes" not in run:
        print("diagnostics not found, skipping comparison")
        return

    try:
        ref_fluxes = load_gkw_table(os.path.join(data_dir, "fluxes.dat"))
        ref_time = load_gkw_table(os.path.join(data_dir, "time.dat"))[:, 0]
    except OSError:
        print("reference data not found, skipping comparison")
        return

    fluxes = run["fluxes"]
    count = max(1, len(fluxes) // 4) if kinetic else min(80, len(fluxes))
    samples = [np.argmin(np.abs(ref_time - t)) for t in run["time"][-count:]]
    print(f"\n{name} time-averaged eflux (last {count} blocks):")
    for i, species in enumerate(("ion", "electron")[:fluxes.shape[1]]):
        sim_avg = np.mean(fluxes[-count:, i, 1])
        ref_avg = np.mean(ref_fluxes[samples, 3 * i + 1])
        error = abs(sim_avg - ref_avg)
        metric = f"rel_err={error / max(abs(ref_avg), 1e-15):.2e}" if kinetic else f"abs_err={error:.2e}"
        print(f"  {species:>10s}: sim={sim_avg:.4e}  ref={ref_avg:.4e}  {metric}")


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "configs", nargs="+", metavar="CONFIG",
        help="YAML config path(s), or a previous run directory to resume",
    )
    p.add_argument(
        "--backend", choices=["auto", "jax", "cuda"], default=None,
        help="nonlinear/linear kernel backend (default: from config, else cuda)",
    )
    prec = p.add_mutually_exclusive_group()
    prec.add_argument("--mp", action="store_true", help="mixed precision (default, FP32 nonlinear FFTs)")
    prec.add_argument("--dp", action="store_true", help="full FP64")
    p.add_argument(
        "--fused-linear", action="store_true",
        help="CUDA: evaluate collisions in the stencil, and fuse RK4 with --linear-arith ds",
    )
    p.add_argument(
        "--fused-bracket", action="store_true",
        help="CUDA: use cuFFT callbacks for mixed precision (default: explicit packing)",
    )
    p.add_argument(
        "--linear-arith", choices=["fp64", "ds"], default=None,
        help="CUDA linear rhs arithmetic: fp64, or ds (double-single, requires parallel_closure: native)",
    )
    p.add_argument("--device", type=int, default=None, help="pin to a single GPU index")
    p.add_argument("--device-list", type=str, default=None, help="comma-separated GPU indices")
    p.add_argument(
        "--n-gpus", type=int, default=0,
        help="shard over this many GPUs; the (species, vpar, mu) layout is chosen from the grid",
    )
    p.add_argument("--n-gpus-sp", type=int, default=0, help="species-axis mesh size (overrides config)")
    p.add_argument("--n-gpus-vp", type=int, default=0, help="vpar-axis mesh size (overrides config)")
    p.add_argument("--n-gpus-mu", type=int, default=0, help="mu-axis mesh size (overrides config)")
    p.add_argument(
        "--mem-fraction", type=float, default=None,
        help="fraction of GPU memory XLA may use (sets XLA_PYTHON_CLIENT_MEM_FRACTION; "
             "e.g. 0.95 for grids near the memory limit)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``gyaradax`` command: ``run``, ``bench``, ``convert`` and ``info``."""
    parser = argparse.ArgumentParser(
        prog="gyaradax",
        description="Gyrokinetic Vlasov-Poisson solver in JAX.",
        epilog=(
            "Adiabatic vs kinetic electrons, electromagnetic terms and velocity-space "
            "sharding are all taken from the YAML config; flags only override it."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a simulation")
    _add_common(run_p)
    run_p.add_argument("--block-size", type=int, default=0, help="steps between checkpoints")
    run_p.add_argument("--n-blocks", type=int, default=0, help="run this many checkpoint blocks")
    run_p.add_argument(
        "--snapshot-every", type=int, default=0,
        help="write the restart snapshot every K blocks and after the last one (default: 1)",
    )
    run_p.add_argument(
        "--n-steps", type=int, default=0,
        help="run N more steps (default: up to the config's solver.n_steps)",
    )
    run_p.add_argument(
        "--from-scratch", action="store_true",
        help="cold start: ignore K-files and the run directory's snapshots",
    )
    run_p.add_argument(
        "--resume-from", type=str, default=None,
        help="resume from a GKW K-file in data_dir (e.g. K03) or a step_*.npz snapshot",
    )
    run_p.add_argument("--output-dir", type=str, default=None, help="override output directory")
    run_p.add_argument(
        "--save-dumps", action=argparse.BooleanOptionalAction, default=None,
        help="keep every restart snapshot instead of only the latest; stored in the run's "
             "config.yaml (--no-save-dumps switches it off)",
    )
    run_p.add_argument(
        "--overwrite", action="store_true",
        help="replace what the output directory holds of another run (or snapshots past "
             "the resumed step) instead of refusing to start",
    )
    run_p.add_argument(
        "--snapshot-dtype", choices=["c128", "c64"], default="c128",
        help="archive precision for df/phi in snapshots (solver stays FP64); "
             "c64 halves them (maps to gksimulate's snapshot_f32)",
    )
    run_p.add_argument(
        "--no-stop-on-nan", dest="stop_on_nan", action="store_false", default=True,
        help="keep integrating after df goes non-finite (default: stop and exit 2)",
    )
    run_p.add_argument("--dry-run", action="store_true", help="set up and report, do not step")
    run_p.add_argument(
        "--telemetry", action="store_true",
        help="write telemetry.jsonl (environment, per-block timings, dt, device memory)",
    )
    run_p.add_argument(
        "--profile", action="store_true",
        help="trace one block with the JAX profiler into profile/ and summarise its GPU kernels",
    )
    run_p.add_argument("--debug", action="store_true", help="--telemetry and --profile")
    run_p.set_defaults(func=_cmd_run)

    bench_p = sub.add_parser("bench", help="measure solver throughput")
    _add_common(bench_p)
    bench_p.add_argument("--steps", type=int, help="steps per block (100 solver, 1 RK4 component)")
    bench_p.add_argument("--report", help="write JSON with configuration, timings and device memory")
    bench_p.add_argument("--gkw-dir", help="include GKW perform.dat and perfloop.dat in the report")
    bench_p.add_argument(
        "--component", choices=("all", "parallel", "vpar", "linear", "nonlinear", "fields", "spectrum", "rk4"),
        help="time individual operators from a common initial state",
    )
    baselines = bench_p.add_mutually_exclusive_group()
    baselines.add_argument("--write-baselines", metavar="DIR", help="save component outputs")
    baselines.add_argument("--check-baselines", metavar="DIR", help="check saved component outputs")
    bench_p.add_argument("--rtol", type=float, default=1e-10, help="maximum relative L2 error")
    bench_p.add_argument("--blocks", type=int, default=5, help="number of timed blocks")
    bench_p.add_argument(
        "--profile", action="store_true",
        help="trace one more block and print its GPU kernel breakdown (trace in --output-dir)",
    )
    bench_p.add_argument("--output-dir", type=str, default=None, help="where --profile writes the trace")
    bench_p.set_defaults(func=_cmd_bench, block_size=0, n_blocks=0, n_steps=0,
                         resume_from=None, save_dumps=False, dry_run=False)

    convert_p = sub.add_parser("convert", help="write a YAML config for a GKW run directory")
    convert_p.add_argument("gkw_dir", help="GKW run directory (input.dat, geom.dat, ...)")
    convert_p.add_argument("output", help="YAML config to write")
    convert_p.set_defaults(func=_cmd_convert)

    info_p = sub.add_parser("info", help="show devices, backends and versions")
    info_p.add_argument("--device-list", type=str, default=None, help="GPUs to report, e.g. 0,1")
    info_p.set_defaults(func=_cmd_info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
