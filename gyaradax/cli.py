"""gyaradax command-line interface: ``run``, ``bench``, ``shard-bench``, ``convert``, ``info``.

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
from typing import Any, Sequence, TypedDict, cast

from omegaconf import OmegaConf

from gyaradax.core.runtime_config import (
    RENAMED_KEYS,
    configure_runtime_env,
    multi_process_launch,
    renamed_key_error,
)

# ---------------------------------------------------------------------------
# config inspection (must stay JAX-free, runs before backend init)
# ---------------------------------------------------------------------------


class ConfigFacts(TypedDict):
    """What we can learn from a config without importing JAX."""

    adiabatic: bool
    parallel: dict[str, Any] | None


def _peek_config(path: str) -> ConfigFacts:
    """Read the handful of switches needed to set up the process environment."""
    cfg = OmegaConf.load(path)
    grid = cfg.get("grid") or {}
    old = cfg.get("sharding")
    if old is not None:
        key = next((k for k in old if k in RENAMED_KEYS), "")
        raise SystemExit(f"error: {path}: {renamed_key_error('sharding', key)}")
    parallel = cfg.get("parallel")
    section = None
    if parallel is not None:
        section = cast(dict[str, Any], OmegaConf.to_container(parallel, resolve=True) or {})
        for key in section:
            if key in RENAMED_KEYS:
                raise SystemExit(f"error: {path}: {renamed_key_error('parallel', key)}")
    return {"adiabatic": bool(grid.get("adiabatic_electrons", True)), "parallel": section}


_OLD_FLAGS = {
    "n_gpus": ("--n-gpus", "--gpus"),
    "n_gpus_sp": ("--n-gpus-sp", "--gpu-split species=N,vpar=N,mu=N"),
    "n_gpus_vp": ("--n-gpus-vp", "--gpu-split species=N,vpar=N,mu=N"),
    "n_gpus_mu": ("--n-gpus-mu", "--gpu-split species=N,vpar=N,mu=N"),
}


def _gpu_count(text: str) -> int | str:
    if text == "all":
        return text
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"--gpus takes a count or all, not {text!r}")
    return int(text)


def _parse_split(text: str) -> dict[str, int]:
    split = {}
    for item in text.split(","):
        axis, _, n = item.partition("=")
        if not n.strip().isdigit():
            raise SystemExit(f"error: --gpu-split takes axis=N pairs (species=2,vpar=1,mu=8), not {text!r}")
        split[axis.strip()] = int(n)
    return split


def _parallel_section(args: argparse.Namespace, facts: ConfigFacts) -> dict[str, Any] | None:
    """The ``parallel`` section with the command-line flags folded in; None runs on one GPU.

    ``--gpus`` replaces the config's GPU count and, unless ``--gpu-split`` is
    given too, lets the planner choose the split again. A ``gpu_split`` without
    ``gpus`` uses as many GPUs as the split holds. ``--device-list`` only picks
    which GPUs are visible.
    """
    section = dict(facts["parallel"]) if facts["parallel"] is not None else None
    flags = {
        "gpus": getattr(args, "gpus", None),
        "gpu_split": _parse_split(args.gpu_split) if getattr(args, "gpu_split", None) else None,
        "node_split": args.node_split.split(",") if getattr(args, "node_split", None) else None,
        "reduce": getattr(args, "reduce", None),
    }
    if any(v is not None for v in flags.values()):
        section = section or {}
        if flags["gpus"] is not None and flags["gpu_split"] is None:
            section.pop("gpu_split", None)
            section.pop("node_split", None)
        section.update({k: v for k, v in flags.items() if v is not None})
    if section is None:
        return None
    split = section.get("gpu_split")
    if section.get("gpus") is None and isinstance(split, dict):
        section["gpus"] = math.prod(int(n) for n in split.values())
    return section


def _configure_env(args: argparse.Namespace, facts_list: Sequence[ConfigFacts]) -> None:
    """Set device visibility and XLA flags before JAX initialises its backend."""
    for key, (old, new) in _OLD_FLAGS.items():
        if getattr(args, key, None) is not None:
            raise SystemExit(f"error: {old} was removed; use {new}")
    sections = [_parallel_section(args, f) for f in facts_list]
    counts = [str(s.get("gpus", 1)) for s in sections if s is not None]
    explicit = [int(n) for n in counts if n.isdigit()]
    multi = multi_process_launch() or "all" in counts or any(n > 1 for n in explicit)
    if args.device is not None and args.device >= 0 and any(n > 1 for n in explicit):
        raise SystemExit(
            f"error: --device {args.device} pins a single GPU but the run asks for "
            f"{max(explicit)}. Drop --device, or use --device-list."
        )
    if getattr(args, "mem_fraction", None):
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_fraction)
    configure_runtime_env(
        device=args.device if args.device is not None else -1,
        device_list=args.device_list,
        multi_gpu=multi,
    )


def _start_jax() -> None:
    from gyaradax import sharding as _sharding

    _sharding.initialize()


def _plan(args: argparse.Namespace, cfg: Any, facts: ConfigFacts) -> tuple[Any, Any]:
    """The run's parallel request and device layout (None for one GPU)."""
    from gyaradax import sharding as _sharding
    from gyaradax.core.params import grid_facts

    section = _parallel_section(args, facts)
    try:
        request = _sharding.parse_parallel(section)
        if section is None:
            return request, None
        return request, _sharding.plan(request, grid_facts(cfg), _sharding.topology())
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None


# ---------------------------------------------------------------------------
# run setup
# ---------------------------------------------------------------------------


class RunSetup(TypedDict):
    df: Any
    geometry: dict[str, Any]
    params: Any
    state: Any
    pre: Any
    output_dir: str
    n_steps: int
    block_size: int
    snapshot_every: int
    save_dumps: bool
    previous_snapshot: str | None
    stale: list[str]
    name: str
    data_dir: str | None
    mesh: Any
    layout: Any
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
    """Build (df, geometry, params, state, pre) and metadata for one config.

    ``run_dir`` (a previous run's directory) resumes from its latest
    ``step_*.npz`` snapshot and keeps writing into it.
    """
    import jax.numpy as jnp
    import numpy as np

    from gyaradax import load_config, sharding as _sharding
    from gyaradax.geometry import compute_geometry_from_config
    from gyaradax.core.params import gkparams_from_config
    from gyaradax.operators.poisson import calculate_phi
    from gyaradax.operators.precompute import linear_precompute
    from gyaradax.solver.driver import _ensure_species_arrays, gk_init
    from gyaradax.solver.rk4 import mode_amplitude
    from gyaradax.core.state import GKState
    from gyaradax.io.gkw import (
        load_geometry,
        load_gkw_k_dump,
        read_gkw_dump_dtim,
        read_gkw_dump_time,
    )

    cfg = load_config(config_path)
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

    overrides: dict[str, Any] = {}
    if args.mp:
        overrides["mixed_precision"] = True
    if args.dp:
        overrides["mixed_precision"] = False
    if args.z2z is not None:
        overrides["use_z2z"] = args.z2z
    backend = args.backend
    if backend:
        overrides["backend"] = backend
    if args.fused_linear:
        overrides["fused_linear"] = True
    if args.fused_bracket:
        overrides["fused_bracket"] = True
    if args.linear_arith:
        overrides["linear_arith"] = args.linear_arith
    request, layout = _plan(args, cfg, facts)
    overrides["parallel_reduce"] = request.reduce
    overrides["mesh_shape"] = layout.shape if layout is not None else (1, 1, 1)
    overrides["mesh_nodes"] = layout.nodes if layout is not None else (1, 1, 1)
    params = gkparams_from_config(cfg, **overrides)

    if data_dir and os.path.exists(os.path.join(str(data_dir), "geom.dat")):
        geometry = cast(dict[str, Any], load_geometry(data_dir))
    else:
        geometry = cast(dict[str, Any], compute_geometry_from_config(cfg))

    n_species = 1
    if not params.adiabatic_electrons:
        n_species = int(jnp.asarray(params.mas).shape[0])

    snapshot = None
    rolling = False
    if not args.from_scratch:
        if args.resume_from and args.resume_from.endswith(".npz"):
            snapshot = args.resume_from
        elif run_dir is not None and not args.resume_from:
            steps = _snapshots(run_dir)
            snapshot = steps[max(steps)] if steps else None
            rolling = snapshot is not None
    k_path = None
    if not args.from_scratch and snapshot is None:
        k_path = _find_k_file(data_dir, args.resume_from)

    if snapshot is not None:
        if not os.path.isfile(snapshot):
            raise SystemExit(f"error: snapshot {snapshot} not found")
        res = tuple(len(geometry[k]) for k in ("intvp", "intmu", "ints", "kxrh", "krho"))
        expected = res if params.adiabatic_electrons else (n_species, *res)
        with np.load(snapshot) as ck:
            if tuple(ck["df"].shape) != expected:
                raise SystemExit(
                    f"error: snapshot df shape {ck['df'].shape} does not match the grid {expected}"
                )
            # host copy until it is placed on the mesh
            df = np.asarray(ck["df"]).astype(np.complex128)
            state = GKState(
                time=jnp.asarray(ck["time"], dtype=jnp.float64),
                step=jnp.asarray(ck["step"], dtype=jnp.int32),
                accumulated_norm_factor=jnp.asarray(ck["accumulated_norm_factor"], dtype=jnp.float64),
                window_start_amp=jnp.asarray(ck["window_start_amp"], dtype=jnp.float64),
                last_growth_rate=jnp.asarray(ck["last_growth_rate"], dtype=jnp.float64),
            )
        geometry = _ensure_species_arrays(geometry, params)
        print(f"  resumed from {snapshot} (step {int(state.step)}, t={float(state.time):.4f})")
    elif k_path is not None:
        res = tuple(len(geometry[k]) for k in ("intvp", "intmu", "ints", "kxrh", "krho"))
        df = load_gkw_k_dump(k_path, res, n_species=n_species)

        dat_path = k_path + ".dat"
        t_start = read_gkw_dump_time(dat_path) if os.path.exists(dat_path) else 0.0
        actual_dt = read_gkw_dump_dtim(dat_path) if os.path.exists(dat_path) else 0.0
        if 0 < actual_dt < params.dt:
            params = replace(params, dt=actual_dt)

        geometry = _ensure_species_arrays(geometry, params)
        phi0 = calculate_phi(geometry, df, params=params)
        amp0 = mode_amplitude(phi0, geometry, params.norm_eps)
        state = GKState(
            time=jnp.array(t_start, dtype=jnp.float64),
            step=jnp.array(0, dtype=jnp.int32),
            accumulated_norm_factor=jnp.ones(len(geometry["krho"]), dtype=jnp.float64),
            window_start_amp=amp0,
            last_growth_rate=jnp.zeros(len(geometry["krho"]), dtype=jnp.float64),
        )
        print(
            f"  resumed from {os.path.basename(k_path)} "
            f"(t={t_start:.4f}, dt={float(params.dt):.4e})"
        )
    else:
        df, geometry, state = gk_init(geometry, params, n_species=n_species)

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

    mesh = _sharding.build_mesh(params)
    if mesh is not None:
        grid = _sharding.grid_shape_from(params, geometry)
        # sharded precompute: full-size arrays never land on one device
        pre = _sharding.precompute_sharded(geometry, params, mesh, grid)
        df = _sharding.shard_df(df, mesh, grid)
    else:
        pre = linear_precompute(geometry, params)
        df = jnp.asarray(df)

    if not (params.adaptive_dt and params.non_linear):
        from gyaradax.cfl import estimate_linear_timestep

        dt_lin = float(estimate_linear_timestep(pre, params=params))
        if dt_lin < params.dt:
            print(
                f"  linear timestep automatically reduced: dt {params.dt:.4e} -> {dt_lin:.4e} "
                "(linear stability estimate)"
            )
            params = replace(params, dt=dt_lin)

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
            ref_times = np.loadtxt(os.path.join(data_dir, "time.dat"))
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
        "df": df,
        "geometry": geometry,
        "params": params,
        "state": state,
        "pre": pre,
        "output_dir": output_dir,
        "n_steps": n_steps,
        "block_size": block_size,
        "snapshot_every": snapshot_every,
        "save_dumps": save_dumps,
        "previous_snapshot": previous_snapshot,
        "stale": stale,
        "name": name,
        "data_dir": data_dir,
        "mesh": mesh,
        "layout": layout,
        "config_path": config_path,
        "effective_config": _effective_config(
            cfg, params, start_step + n_steps, saved_block_size, snapshot_every, save_dumps, layout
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
    layout: Any = None,
) -> Any:
    """The config with the command-line choices folded in, so the run directory reproduces it."""
    eff = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for key, value in (
        ("solver.backend", params.backend),
        ("solver.mixed_precision", bool(params.mixed_precision)),
        ("solver.use_z2z", bool(params.use_z2z)),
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
    if layout is not None:
        eff.parallel = _parallel_record(layout, params.parallel_reduce)
    return eff


def _parallel_record(layout: Any, reduce: str) -> dict[str, Any]:
    """The resolved layout as an explicit ``parallel`` section."""
    from gyaradax.sharding import AXIS_NAMES

    record: dict[str, Any] = {
        "gpus": math.prod(layout.shape),
        "gpu_split": dict(zip(AXIS_NAMES, layout.shape)),
        "reduce": reduce,
    }
    across = [a for a, n in zip(AXIS_NAMES, layout.nodes) if n > 1]
    if across:
        record["node_split"] = across
    return record


def _write_run_record(setup: RunSetup) -> None:
    """config.yaml and geometry.pkl for the run, and one line per invocation in run_info.jsonl."""
    import socket

    from gyaradax.diagnostics.telemetry import _git_revision
    from gyaradax.io.rundir import save_run_metadata

    from gyaradax import sharding as _sharding

    if not _sharding.is_writer():
        return
    out = setup["output_dir"]
    save_run_metadata(out, setup["effective_config"], setup["geometry"])
    params = setup["params"]
    record = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "argv": sys.argv,
        "gyaradax": _git_revision(),
        "config": os.path.abspath(setup["config_path"]),
        "resumed_from": setup["resumed_from"],
        "start_step": setup["start_step"],
        "target_step": setup["start_step"] + setup["n_steps"],
        "backend": params.backend,
        "mesh": list(params.mesh_shape),
        "mesh_nodes": list(params.mesh_nodes),
        "parallel_reduce": params.parallel_reduce,
    }
    if setup["layout"] is not None:
        record["predicted_ms_per_step"] = round(setup["layout"].step_s * 1e3, 3)
    with open(os.path.join(out, "run_info.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _bracket_name(params: Any, shape: Sequence[int]) -> str | None:
    if params.backend == "jax" or not _cuda_available():
        return None
    from gyaradax.backends import _cuda
    from gyaradax.operators.precompute import extended_firstdim_fft_size

    _cuda._register_ffi()
    if os.environ.get("GYARADAX_BRACKET", "auto") == "v5":
        return "v5"
    kinetic = len(shape) == 6
    sp, vp, mu = params.mesh_shape
    n_dev = max(1, vp * mu * (sp if kinetic else 1))
    nky, ns, nmu = shape[-1], shape[-3], shape[-4]
    _, reason = _cuda._v6_row_size(
        not params.mixed_precision,
        extended_firstdim_fft_size(nky)[0],
        nky,
        math.prod(shape[:-2]) // n_dev,
        shape[0] if kinetic else 1,
        nmu * ns,
    )
    return "v6" if reason is None else f"v5 ({reason})"


def _describe(setup: RunSetup, config_path: str) -> None:
    """Print a one-screen summary of what is about to run."""
    import jax

    from gyaradax.io.rundir import print_params

    params = setup["params"]
    mode = "adiabatic" if params.adiabatic_electrons else "kinetic"
    em = [n for n, on in (("A_par", params.nlapar), ("B_par", params.nlbpar)) if on]
    mesh = setup["mesh"]

    print("=" * 88)
    print(f"{mode}{' + EM(' + '+'.join(em) + ')' if em else ''}: {setup['name']} ({config_path})")
    print("=" * 88)
    print_params(params, grid_shape=setup["df"].shape)
    print(f"  backend={params.backend}  mixed_precision={params.mixed_precision}")
    if params.backend == "jax" and _cuda_available():
        print("  note: the CUDA backend is built; --backend cuda runs ~3x faster per step")
    if mesh is not None:
        shape = setup["df"].shape
        sp, vp, mu = params.mesh_shape
        axes: tuple[int, ...] = (vp, mu) if len(shape) == 5 else (sp, vp, mu)
        local = tuple(n // k for n, k in zip(shape, axes)) + tuple(shape[len(axes) :])
        gib = math.prod(local) * 16 / 2**30
        print(f"  parallel: {setup['layout'].describe(params.parallel_reduce)}")
        print(f"  df block {local} ({gib:.2f} GiB) per device")
    else:
        print(f"  parallel: none (single device {jax.devices()[0]})")
    every = setup["snapshot_every"]
    print(
        f"  n_steps={setup['n_steps']}, checkpoint_interval={setup['block_size']}, "
        f"snapshot every {every} block{'s' if every > 1 else ''}"
    )
    print(f"  output: {setup['output_dir']}")
    debug = [n for n in ("telemetry", "profile") if setup[n]]
    if debug:
        print(f"  debug: {', '.join(debug)} (written to the output directory)")


def _cuda_available() -> bool:
    try:
        from gyaradax.backends import _cuda

        return bool(_cuda.is_available())
    except Exception:
        return False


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
    _start_jax()

    if len(args.configs) > 1:
        return _run_batched(args, run_dirs)
    return _run_single(args, args.configs[0], run_dirs[0])


def _run_telemetry(setup: RunSetup) -> Any:
    from gyaradax import sharding as _sharding

    if not setup["telemetry"] or not _sharding.is_writer():
        return None
    import jax

    from gyaradax.diagnostics.telemetry import RunTelemetry

    params = setup["params"]
    mesh = setup["mesh"]
    local = jax.process_index()
    devices = (
        [d for d in mesh.devices.flat if d.process_index == local]
        if mesh is not None
        else [jax.devices()[0]]
    )
    return RunTelemetry(
        setup["output_dir"],
        {
            "config": os.path.abspath(setup["config_path"]),
            "resumed_from": setup["resumed_from"],
            "grid": list(setup["df"].shape),
            "backend": params.backend,
            "bracket": _bracket_name(params, setup["df"].shape),
            "mixed_precision": bool(params.mixed_precision),
            "fused_linear": bool(params.fused_linear),
            "fused_bracket": bool(params.fused_bracket),
            "linear_arith": params.linear_arith,
            "mesh": list(params.mesh_shape),
            "mesh_nodes": list(params.mesh_nodes),
            "start_step": setup["start_step"],
            "n_steps": setup["n_steps"],
            "block_size": setup["block_size"],
            "snapshot_every": setup["snapshot_every"],
        },
        devices,
    )


def _start_run(setup: RunSetup) -> Any:
    from gyaradax import sharding as _sharding

    if not _sharding.is_writer():
        return _run_telemetry(setup)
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
    from gyaradax import sharding as _sharding

    print(f"output: {setup['output_dir']}")
    if setup["data_dir"] and _sharding.is_writer():
        _report(setup["output_dir"], setup["data_dir"], setup["name"], not setup["params"].adiabatic_electrons)
    if os.path.exists(os.path.join(setup["output_dir"], "DIVERGED")):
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
        setup["df"],
        setup["geometry"],
        setup["params"],
        setup["state"],
        setup["n_steps"],
        pre=setup["pre"],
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

    if any(s["mesh"] is not None for s in setups):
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
    for key, what in (
        ("df", "grid shapes"),
        ("params", "static parameters"),
        ("geometry", "geometries"),
        ("pre", "precomputed coefficients"),
    ):
        first = layout(setups[0][key])
        if any(layout(s[key]) != first for s in setups[1:]):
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
        jnp.stack([s["df"] for s in setups]),
        _stack([s["geometry"] for s in setups]),
        _stack([s["params"] for s in setups]),
        _stack([s["state"] for s in setups]),
        setups[0]["n_steps"],
        pre_batch=_stack([s["pre"] for s in setups]),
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
    """Time the solver loop only: same setup as ``run``, no I/O."""
    _resolve_args(args)
    facts = [_peek_config(args.configs[0])]
    _configure_env(args, facts)
    _start_jax()

    import jax
    import numpy as np

    from gyaradax.solver.rk4 import gksolve
    from gyaradax.diagnostics.telemetry import device_memory, profile_block

    args.from_scratch = True
    setup = _setup_run(args.configs[0], args)
    _describe(setup, args.configs[0])

    df, state = setup["df"], setup["state"]
    geometry, params, pre = setup["geometry"], setup["params"], setup["pre"]

    print(f"\nwarmup (compilation) — {args.steps} steps x {args.blocks} blocks")
    w0 = time.time()
    df_w, _, state_w = gksolve(df, geometry, params, state, n_steps=args.steps, pre=pre)
    jax.block_until_ready(df_w)
    print(f"compilation: {time.time() - w0:.2f}s")

    mesh = setup["mesh"]
    devices = list(mesh.local_devices) if mesh is not None else [jax.devices()[0]]
    times = []
    for i in range(args.blocks):
        t0 = time.time()
        df, _, state = gksolve(df, geometry, params, state, n_steps=args.steps, pre=pre)
        jax.block_until_ready(df)
        dt = time.time() - t0
        times.append(dt)
        print(
            f"  block {i + 1}/{args.blocks}: {dt:.3f}s "
            f"({args.steps / dt:.2f} steps/s, {dt * 1000 / args.steps:.2f} ms/step)"
        )

    # first block carries lazy-init overhead; report the steady-state median
    steady = args.steps / float(np.median(times[1:] if len(times) > 1 else times))
    peak = max(device_memory(devices)["process_peak_gib"])
    print("\n" + "=" * 60)
    print(f"  steady-state: {steady:.2f} steps/s ({1000 / steady:.2f} ms/step)")
    print(f"  VRAM/device : {peak:.2f} GiB peak since start (busiest of {len(devices)} device(s))")
    print("=" * 60)
    if args.profile:
        import tempfile

        out = args.output_dir or tempfile.mkdtemp(prefix="gyaradax_profile_")
        with profile_block(out, args.steps, int(state.step)):
            df, _, state = gksolve(df, geometry, params, state, n_steps=args.steps, pre=pre)
            jax.block_until_ready(df)
    return 0


def _cmd_shard_bench(args: argparse.Namespace) -> int:
    """Time every valid split of ``--gpus`` GPUs and rank them against the cost model."""
    _resolve_args(args)
    facts = _peek_config(args.configs[0])
    _configure_env(args, [facts])
    _start_jax()

    import gc

    import jax
    import numpy as np

    from gyaradax import sharding as _sharding
    from gyaradax.core.params import grid_facts
    from gyaradax.solver.rk4 import gksolve

    request, layout = _plan(args, OmegaConf.load(args.configs[0]), facts)
    if layout is None:
        raise SystemExit("error: shard-bench needs --gpus or a parallel section")
    gpus = math.prod(layout.shape)
    grid = grid_facts(OmegaConf.load(args.configs[0]))
    open_request = request._replace(gpus=gpus, gpu_split=None)
    found = _sharding.candidates(gpus, grid, _sharding.topology(), open_request)
    print(f"{len(found)} valid split(s) of {gpus} GPUs; {args.steps} steps x {args.blocks} blocks each")
    args.from_scratch = True
    rows = []
    for cand in found:
        args.gpus = gpus
        args.gpu_split = ",".join(f"{a}={n}" for a, n in zip(_sharding.AXIS_NAMES, cand.shape))
        across = [a for a, n in zip(_sharding.AXIS_NAMES, cand.nodes) if n > 1]
        args.node_split = ",".join(across) or None
        setup = _setup_run(args.configs[0], args)
        df, state = setup["df"], setup["state"]
        geometry, params, pre = setup["geometry"], setup["params"], setup["pre"]
        df, _, state = gksolve(df, geometry, params, state, n_steps=args.steps, pre=pre)
        jax.block_until_ready(df)
        times = []
        for _ in range(args.blocks):
            t0 = time.time()
            df, _, state = gksolve(df, geometry, params, state, n_steps=args.steps, pre=pre)
            jax.block_until_ready(df)
            times.append((time.time() - t0) / args.steps)
        measured = float(np.median(times))
        rows.append((measured, cand))
        print(f"  {cand.describe(params.parallel_reduce)}: measured {measured * 1e3:.2f} ms/step", flush=True)
        del setup, df, state, geometry, params, pre
        gc.collect()
        jax.clear_caches()
    print("\n" + "=" * 88)
    print(f"{'rank':>4}  {'species':>7} {'vpar':>4} {'mu':>4}  {'nodes (sp,vp,mu)':>16}  "
          f"{'measured ms':>11}  {'model ms':>8}  {'model rank':>10}")
    model_rank = {id(c): i + 1 for i, c in enumerate(found)}
    for i, (measured, cand) in enumerate(sorted(rows, key=lambda r: r[0])):
        print(f"{i + 1:>4}  {cand.shape[0]:>7} {cand.shape[1]:>4} {cand.shape[2]:>4}  "
              f"{str(cand.nodes):>16}  {measured * 1e3:>11.2f}  {cand.step_s * 1e3:>8.2f}  "
              f"{model_rank[id(cand)]:>10}")
    print("=" * 88)
    return 0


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

    import jax
    import jaxlib

    import gyaradax
    from gyaradax.backends import _cuda

    print(f"gyaradax   : {getattr(gyaradax, '__version__', 'dev')} ({os.path.dirname(gyaradax.__file__)})")
    print(f"python     : {sys.version.split()[0]} ({sys.executable})")
    print(f"jax/jaxlib : {jax.__version__} / {jaxlib.__version__}")
    try:
        devices = jax.devices()
    except RuntimeError as exc:
        print(f"devices    : UNAVAILABLE — {exc}")
        return 1
    print(f"devices    : {len(devices)} x {devices[0].device_kind if devices else 'none'}")
    for d in devices:
        print(f"             [{d.id}] {d}")
    try:
        cuda_ok = _cuda.is_available()
    except Exception as exc:  # pragma: no cover - diagnostic path
        cuda_ok = False
        print(f"cuda kernels: error — {exc}")
    print(f"cuda backend: {'available' if cuda_ok else 'not available (JAX backend only)'}")
    print(f"lib path    : {_cuda.LIB_PATH} ({'present' if _cuda.LIB_PATH.exists() else 'missing'})")
    if cuda_ok:
        _cuda._register_ffi()
        forced = os.environ.get("GYARADAX_BRACKET")
        bracket = "v5 (library built without cuFFTDx)"
        if _cuda._has_bracket_v6:
            archs, sizes = _cuda.v6_build(False)
            sms = ", ".join(str(a // 10) for a in archs)
            bracket = f"v6 (cuFFTDx, SM {sms}; v5 with a warning elsewhere)"
        print(f"bracket     : {bracket}{f'; GYARADAX_BRACKET={forced}' if forced else ''}")
        if _cuda._has_bracket_v6:
            cover = f"nky <= {(max(sizes) + 2) // 3}" if sizes else "none on this GPU"
            print(f"v6 sizes    : {', '.join(map(str, sizes))} ({cover})")
    nccl = importlib.util.find_spec("nvidia.nccl") is not None
    missing = "missing — multi-GPU needs nvidia-nccl-cu13 (cuda13 extra)"
    print(f"nccl        : {'found' if nccl else missing}")
    if len(devices) > 1:
        print(f"multi-GPU   : run with --gpus {len(devices)} (split chosen from the grid)")
    return 0


def _report(output_dir: str, data_dir: str, name: str, kinetic: bool) -> None:
    """Compare time-averaged fluxes against a GKW reference directory."""
    import numpy as np

    flux_path = os.path.join(output_dir, "fluxes.npz")
    growth_path = os.path.join(output_dir, "growth.npz")
    if not os.path.exists(flux_path):
        print("diagnostics not found, skipping comparison")
        return

    fluxes_data = np.load(flux_path)["fluxes"]
    sim_times = np.load(growth_path)["time"]
    try:
        ref_fluxes = np.loadtxt(os.path.join(data_dir, "fluxes.dat"))
        ref_time = np.loadtxt(os.path.join(data_dir, "time.dat"))
    except (FileNotFoundError, OSError):
        print("reference data not found, skipping comparison")
        return

    if kinetic and fluxes_data.ndim == 3:
        avg_start = max(0, len(fluxes_data) - len(fluxes_data) // 4)
        n_avg = len(fluxes_data) - avg_start
        print(f"\n{name} time-averaged eflux (last {n_avg} blocks):")
        for sp_idx, (sp_name, ref_col) in {0: ("ion", 1), 1: ("electron", 4)}.items():
            if sp_idx >= fluxes_data.shape[1]:
                continue
            sim_avg = np.mean(fluxes_data[avg_start:, sp_idx, 1])
            ref_avg = np.mean(
                [ref_fluxes[np.argmin(np.abs(ref_time - t)), ref_col] for t in sim_times[avg_start:]]
            )
            rel_err = abs(sim_avg - ref_avg) / max(abs(ref_avg), 1e-15)
            print(f"  {sp_name:>10s}: sim={sim_avg:.4e}  ref={ref_avg:.4e}  rel_err={rel_err:.2e}")
    else:
        avg_count = 80
        sim_avg = np.mean(fluxes_data[-avg_count:, 1])
        ref_avg = np.mean(
            [ref_fluxes[np.argmin(np.abs(ref_time - t)), 1] for t in sim_times[-avg_count * 3 :]]
        )
        print(f"\n{name} time-averaged eflux (last {avg_count}):")
        print(f"  sim={sim_avg:.4e}  ref={ref_avg:.4e}  abs_err={abs(sim_avg - ref_avg):.2e}")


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
        help="nonlinear/linear kernel backend (default: from config, else jax)",
    )
    prec = p.add_mutually_exclusive_group()
    prec.add_argument("--mp", action="store_true", help="mixed precision (FP32 nonlinear FFTs)")
    prec.add_argument("--dp", action="store_true", help="full FP64")
    p.add_argument(
        "--fused-linear", action="store_true",
        help="CUDA: fused electrostatic linear kernel (collisions, rk4 stages, field moments)",
    )
    p.add_argument(
        "--fused-bracket", action="store_true",
        help="CUDA: mixed-precision bracket packs/unpacks inside the cuFFT passes (faster on B300)",
    )
    p.add_argument(
        "--linear-arith", choices=["fp64", "ds"], default=None,
        help="CUDA linear rhs arithmetic: fp64, or ds (double-single, for weak-FP64 GPUs)",
    )
    p.add_argument("--z2z", action="store_true", default=None, help="Z2Z FFT for the nonlinear term")
    p.add_argument("--no-z2z", dest="z2z", action="store_false", help="R2C FFT for the nonlinear term")
    p.add_argument("--device", type=int, default=None, help="pin to a single GPU index")
    p.add_argument("--device-list", type=str, default=None, help="comma-separated GPU indices")
    p.add_argument(
        "--gpus", type=_gpu_count, default=None,
        help="parallel.gpus: shard over this many GPUs (or all), split chosen from the grid",
    )
    p.add_argument(
        "--gpu-split", type=str, default=None,
        help="parallel.gpu_split, e.g. species=2,vpar=1,mu=8",
    )
    p.add_argument(
        "--node-split", type=str, default=None,
        help="parallel.node_split: axes split across nodes, in order, e.g. species,mu",
    )
    p.add_argument(
        "--reduce", choices=["psum", "ordered"], default=None,
        help="parallel.reduce: how partial velocity sums are added across GPUs",
    )
    for old in ("--n-gpus", "--n-gpus-sp", "--n-gpus-vp", "--n-gpus-mu"):
        p.add_argument(old, type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--mem-fraction", type=float, default=None,
        help="fraction of GPU memory XLA may use (sets XLA_PYTHON_CLIENT_MEM_FRACTION; "
             "e.g. 0.95 for grids near the memory limit)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Argument parser of the ``gyaradax`` command: ``run``, ``bench``, ``shard-bench``, ``convert``, ``info``."""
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
    bench_p.add_argument("--steps", type=int, default=100, help="steps per timed block")
    bench_p.add_argument("--blocks", type=int, default=5, help="number of timed blocks")
    bench_p.add_argument(
        "--profile", action="store_true",
        help="trace one more block and print its GPU kernel breakdown (trace in --output-dir)",
    )
    bench_p.add_argument("--output-dir", type=str, default=None, help="where --profile writes the trace")
    bench_p.set_defaults(func=_cmd_bench, block_size=0, n_blocks=0, n_steps=0,
                         resume_from=None, save_dumps=False, dry_run=False)

    shard_p = sub.add_parser(
        "shard-bench", help="time every valid GPU split of a config and rank it against the model"
    )
    _add_common(shard_p)
    shard_p.add_argument("--steps", type=int, default=30, help="steps per timed block")
    shard_p.add_argument("--blocks", type=int, default=3, help="number of timed blocks")
    shard_p.set_defaults(func=_cmd_shard_bench, block_size=0, n_blocks=0, n_steps=0,
                         resume_from=None, save_dumps=False, dry_run=False, output_dir=None,
                         overwrite=True)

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
