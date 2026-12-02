"""The metadata tree and the run folder of the unified data schema, as in ``neugk_jax.dataset.schema``.

A run folder ``<run_id>/`` holds ``conditions.json``, ``manifest.json``, ``diagnostics.npz``, ``fields/f``,
``fields/phi``, ``linear/`` and ``restart/``. :func:`write_run` writes its documents from the flat metadata,
:func:`read_run` reads the metadata back through ``manifest.json -> provenance.key_map``.
"""

import datetime
import functools
import json
import os
import re

import numpy as np

FLUX_LABELS = ("pflux", "eflux", "vflux")
# keys left out of metadata_light (the per-element df and phi moments)
LIGHT_DROP_KEYS = ("df_min", "df_max", "df_var", "df_mean", "df_std", "phi_min", "phi_max", "phi_var")

SCHEMA_VERSION = 3
_GROUPS = {
    "run": "simulation_code source_config stable outcome quantization hdisp_rerun_of appended_from hand_label",
    "params": "species n_species ion_species_index electron_species_index ion_temp_grad electron_temp_grad "
              "density_grad temp_ratio ion_temp electron_temp rlt rln tmp q s_hat eps coll_freq",
    "layout": "resolution df_shape phi_shape axis_order channel_layout real_space_convention phi_layout "
              "phi_convention",
    "frames": "timesteps solver_steps phi_source phi_source_frames phi_ky_switch quant_phi_df_err "
              "quant_flux_err first_frame thinned_from thinning_spacing "
              "saturation_time extension_start clipped_t_start saturation_offset",
    "fluxes": "flux flux_labels kyspec kxspec growth fluxspec",
    "flags": "sus_underresolved sus_reason broken broken_note frames_dropped frames_dropped_count banded_from_t",
}
_PREFIXED = {
    ("trace", "trace_"): "timesteps solver_steps flux growth nyq_zonal nyq_nonzonal",
    ("linear", "files", "linear_"): "bin poten_bin shape poten_shape layout poten_layout space k_bin k_bin_shape",
    ("linear", "provenance", "linear_"): "code source schema criterion dt fds gate t",
    ("linear", "convergence", "linear_"): "time settled stop stopped_early t_end_requested stop_note gamma_drift",
    ("linear", "grid", "linear_"): "ky kxrh kthnorm ky_convention",
    ("linear", "spectrum", "linear_"): "gamma omega gamma_std omega_std gamma_max peak_ky gamma_max_lowky low_ky",
    ("linear", "flux", "linear_"): "flux_labels flux flux_ky flux_kxy weight_ky weight_ky_allkx flux_ky_chain0 "
                                   "phi2_ky phi2_kxy phi2_ky_chain0",
    ("linear", "history", "linear_hist_"): "t gamma omega weight_t weight_ky",
}
_STATS = {"df": "mean var std min max", "phi": "mean var std min max",
          "flux": "mean var std min max", "df_window": "mean var min max count frames",
          "h_window": "mean var min max count frames", "df_frame": "mean var min max count",
          "h_frame": "mean var min max count"}


def _paths() -> dict:
    paths = {"geometry": ("geometry",), "ds": ("geometry", "ds")}
    paths.update({f"{b}_stats_agg_axes": ("stats", b, "agg_axes") for b in ("df", "h")})
    for group, keys in _GROUPS.items():
        paths.update({k: (group, k) for k in keys.split()})
    for (*where, prefix), keys in _PREFIXED.items():
        paths.update({prefix + k: (*where, k) for k in keys.split()})
    paths["linear_rms"] = ("linear", "rms", "rms")
    paths.update({f"linear_rms_{k}": ("linear", "rms", k) for k in ("ky", "cky", "kxky", "ckxky", "count")})
    for field, keys in _STATS.items():
        paths.update({f"{field}_{k}": ("stats", field, k) for k in keys.split()})
    return paths


TREE_PATHS = _paths()

_MISSING = object()


def nest_metadata(flat: dict) -> dict:
    """Grouped tree of flat metadata; keys without a place in :data:`TREE_PATHS` go to ``extra``."""
    if flat.get("schema") == SCHEMA_VERSION:
        return flat
    tree = {"schema": SCHEMA_VERSION}
    extra = {k: v for k, v in flat.items() if k not in TREE_PATHS}
    if extra:
        tree["extra"] = extra
    if "geometry" in flat:
        # a copy: ds joins the geometry group of the tree, not the caller's dict
        tree["geometry"] = dict(flat["geometry"])
    for key, value in flat.items():
        if key == "geometry" or key in extra:
            continue
        *parents, leaf = TREE_PATHS[key]
        node = tree
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return tree


def flatten_metadata(meta: dict) -> dict:
    """Flat view of grouped metadata (flat layouts are returned unchanged)."""
    if meta.get("schema") != SCHEMA_VERSION:
        return meta
    flat = {}
    for key, path in TREE_PATHS.items():
        node = meta
        for p in path:
            node = node.get(p, _MISSING) if isinstance(node, dict) else _MISSING
        if node is not _MISSING:
            flat[key] = node
    if "geometry" in flat:
        flat["geometry"] = {k: v for k, v in flat["geometry"].items() if k != "ds"}
    return {**flat, **meta.get("extra", {})}


RUN_SCHEMA_VERSION = "4.0-trial"
RUN_ID = re.compile(r"^([ak])v\d+[a-z]?_\d{5}(__rt\d+)?$")
# the metadata sets, named in the key map after the pickles of the old layout
LIGHT, FULL, PRUNED = "metadata_light.pkl", "metadata.pkl", "metadata_pruned_frames.pkl"
_JSON_GROUPS = ("linear.files", "linear.provenance", "linear.convergence")
_DIAG, _LINEAR_DIAG = "diagnostics.npz", "linear/diagnostics.npz"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def _leaves(obj, prefix: str = "") -> dict:
    if not isinstance(obj, dict):
        return {prefix: obj}
    out = {}
    for k, v in obj.items():
        out.update(_leaves(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def _is_array(v) -> bool:
    return (isinstance(v, np.ndarray) and v.dtype != object) or (
        isinstance(v, np.generic) and not isinstance(v, (np.str_, np.bytes_))
    )


def simulator(cfg) -> str:
    backend = ((cfg or {}).get("solver") or {}).get("backend")
    return {"cuda": "gyaradax-cuda", "jax": "gyaradax-jax"}.get(backend, "gyaradax")


def _target(fname: str, path: str, value):
    """``(npz file, key)`` or the json pointer parts of one metadata key."""
    if fname == PRUNED:
        if not _is_array(value):
            return None, ["metadata", fname[:-4], *path.split(".")]
        return _DIAG, "removed.t" if path == "timesteps" else f"removed.{path}"
    if path.startswith(_JSON_GROUPS) or not _is_array(value):
        return None, ["metadata", fname[:-4], *path.split(".")]
    group, _, rest = path.partition(".")
    if group == "linear":
        return _LINEAR_DIAG, rest
    if group == "frames":
        if rest == "timesteps":
            return _DIAG, "frames.t"
        return _DIAG, ("quality." if rest.startswith("quant_") else "frames.") + rest
    places = {"fluxes": "frames", "stats": "moments", "geometry": "coords", "params": "params", "layout": "layout",
              "run": "run"}
    if group == "trace":
        return _DIAG, "trace.t" if rest == "timesteps" else f"trace.{rest}"
    if group in places:
        return _DIAG, f"{places[group]}.{rest}"
    raise KeyError(f"{fname}:{path}: no place for this key")


def _convert(sets: dict):
    """npz arrays, their source keys, the manifest's metadata mirror and the key map of the metadata ``sets``."""
    npz, sources, mirror, key_map = {_DIAG: {}, _LINEAR_DIAG: {}}, {}, {}, {}
    light = _leaves(sets[LIGHT])
    for fname in (LIGHT, FULL, PRUNED):
        if sets.get(fname) is None:
            continue
        for key, value in _leaves(sets[fname]).items():
            if fname == FULL and key in light:
                key_map[f"{fname}:{key}"] = key_map[f"{LIGHT}:{key}"]
                continue
            file, where = _target(fname, key, value)
            if file is None:
                node = mirror
                for part in where[1:-1]:
                    node = node.setdefault(part, {})
                node[where[-1]] = _jsonable(value)
                key_map[f"{fname}:{key}"] = "json:manifest.json:/" + "/".join(where)
            else:
                npz[file][where] = np.asarray(value)
                sources[(file, where)] = f"{fname}:{key}"
                key_map[f"{fname}:{key}"] = f"npz:{file}:{where}"
    return npz, sources, mirror, key_map, light


def _conditions(cfg: dict, light: dict, run_id: str, mode: str) -> dict:
    ph, ge, gr = cfg.get("physics") or {}, dict(cfg.get("geometry") or {}), cfg.get("grid") or {}
    names = list(light.get("params.species", ())) or ["ion"]
    n = len(names)

    def get(k):
        v = ph.get(k)
        return ((list(v) if isinstance(v, (list, tuple)) else [v]) + [None] * n)[:n] if k in ph else [None] * n

    rlt, rln, mas, tmp, de, signz, vthrat = (get(k) for k in ("rlt", "rln", "mas", "tmp", "de", "signz", "vthrat"))
    species = [{"name": names[i], "charge": signz[i], "mass": mas[i], "temperature": tmp[i], "density": de[i],
                "vthrat": vthrat[i], "rlt": rlt[i], "rln": rln[i]} for i in range(n)]
    ii = names.index("ion") if "ion" in names else 0
    ie = names.index("electron") if "electron" in names else None
    coll = cfg.get("collisions") or {}
    beta = light.get("geometry.beta")
    return {
        "schema_version": RUN_SCHEMA_VERSION, "run_id": run_id, "base_run": run_id, "mode": mode,
        "geometry": ge,
        "physics": {
            "species": species,
            "adiabatic_electrons": bool(gr.get("adiabatic_electrons", ie is None)),
            "beta": None if beta is None else float(np.asarray(beta)),
            "electromagnetic": float(np.asarray(light.get("geometry.nlapar", 0.0))) != 0.0,
            "collisions": coll if coll and coll.get("enabled", True) else None,
            "rlt_i": rlt[ii], "rln": rln[ii],
            "rlt_e": rlt[ie] if ie is not None else None,
            "te_ti": tmp[ie] / tmp[ii] if ie is not None and tmp[ie] is not None else None,
            "mass_ratio_e": mas[ie] / mas[ii] if ie is not None and mas[ie] is not None else None,
        },
        "extra": None,
        "normalization": "gkw",
        "units": {"gradients": "R/L", "flux": "GKW gyro-Bohm", "time": "R_ref / v_th,ref"},
    }


@functools.cache
def _revision():
    from gyaradax.diagnostics.telemetry import _git_revision

    return _git_revision()


def run_files(run_dir: str) -> list:
    out = []
    for sub in ("fields/f", "fields/phi", "linear", "restart"):
        d = os.path.join(run_dir, sub)
        if os.path.isdir(d):
            out += [f"{sub}/{n}" for n in sorted(os.listdir(d)) if ".tmp" not in n]
    return out


def restart_record(run_dir: str):
    path = os.path.join(run_dir, "restart", "state.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as st:
        return {"state": "restart/state.npz", "config": "restart/config.yaml",
                **{k: st[k].item() for k in ("frame", "time", "step")}}


def run_documents(sets: dict, *, run_id: str, mode: str, files: list, config: dict, resume_config=None,
                  restart=None, created=None) -> tuple:
    """``conditions.json``, ``manifest.json`` and the npz arrays of a run folder.

    Every key of the metadata ``sets`` gets one place, recorded in ``manifest.json -> provenance.key_map``:
    arrays in ``diagnostics.npz`` / ``linear/diagnostics.npz``, other values in ``manifest.json -> metadata``.

    Args:
        sets: Grouped metadata of :data:`LIGHT`, :data:`FULL` and, after a cut, :data:`PRUNED`.
        run_id: The run's id, its folder name.
        mode: ``adiabatic`` or ``kinetic``.
        files: Files of the run folder relative to it (:func:`run_files`).
        config: The config of the leg that wrote frame 0.
        resume_config: ``restart/config.yaml``, or None.
        restart: :func:`restart_record`, or None.
        created: Creation time of the run folder; default now.

    Returns:
        ``(conditions, manifest, npz)``; ``npz`` maps a file to its arrays.
    """
    npz, sources, mirror, key_map, light = _convert(sets)
    rcfg = resume_config
    t = np.asarray(light["frames.timesteps"], np.float64)
    T = len(t)
    f_files = [f for f in files if f.startswith("fields/f/")]
    phi_files = [f for f in files if f.startswith("fields/phi/")]
    notes = []
    if not phi_files and light.get("flags.frames_dropped_count") == T:
        notes.append(f"no frame files stored (flags.frames_dropped {light.get('flags.frames_dropped')}); "
                     "the per-frame values are in diagnostics.npz")
    elif len(phi_files) != T or len(f_files) not in (0, T):
        raise ValueError(f"{run_id}: {len(phi_files)} phi / {len(f_files)} f files for {T} timesteps")

    ext = light.get("frames.extension_start")
    legs = [simulator(config)] + ([simulator(rcfg)] if ext is not None and rcfg is not None else [])
    bounds = [(0, (ext if len(legs) > 1 else T) - 1)] + ([(ext, T - 1)] if len(legs) > 1 else [])
    segments = []
    for i, (a, b) in enumerate(bounds):
        seg = {"id": i, "simulator": legs[i], "frames": [a, b], "t": [t[a], t[b]]}
        if i > 0:
            seg["changes"] = {"time_gap": [t[a - 1], t[a]],
                              "settings": sorted(k for k in set(config) | set(rcfg) if config.get(k) != rcfg.get(k))}
        segments.append(seg)
    restart_note = None
    if restart is not None and restart["frame"] != T - 1:
        restart_note = (f"restart state is at frame {restart['frame']} (t {restart['time']}), not at the last "
                        f"frame {T - 1}: a later leg has not ended")

    pruned = npz[_DIAG].get("removed.t")
    removed = None if pruned is None else {
        "count": int(len(pruned)), "t_range": [float(pruned.min()), float(pruned.max())], "passes": 1}
    has_linear = "linear/linear.bin" in files and "linear/linear_poten.bin" in files
    contents = (["f"] if f_files else []) + (["phi"] if phi_files else []) + ["diagnostics"] \
        + (["linear"] if has_linear else []) + (["restart"] if restart else [])

    def describe(file):
        return {k: {"shape": list(v.shape), "dtype": str(v.dtype), "units": None, "description": None,
                    "source": sources.get((file, k))} for k, v in npz[file].items()}

    m = RUN_ID.match(run_id)
    generation, extra = (re.fullmatch(r"([ak]v\d+)([a-z]?)", run_id.split("_")[0]).groups() if m else (None, ""))
    manifest = {
        "schema_version": RUN_SCHEMA_VERSION, "run_id": run_id, "mode": mode,
        "provenance": {"old_folder_name": None, "old_path": None, "previous_paths": [], "sources": {},
                       "converter": {"script": "gyaradax.io.dataset", "repo_commit": _revision()},
                       "created": created or datetime.datetime.now().isoformat(timespec="seconds"),
                       "history": [], "key_map": key_map},
        "campaign": {"id": None, "generation": generation, "extra": extra or None,
                     "directory": light.get("run.source_config")},
        "solver": {"grid": config.get("grid"), "segments": [
            {"segment": s["id"], "simulator": s["simulator"], "numerics": ((config if s["id"] == 0 else rcfg) or {}).get("solver")}
            for s in segments], "linear": mirror.get("metadata_light", {}).get("linear")},
        "command": {"input_dat": None, "configs": {"config.yaml": config, "resume/config.yaml": rcfg},
                    "command_line": None, "resume": "gyaradax run <run folder>" if restart else None},
        "extended": False if ext is None else {"extension_start": ext, "from_time": t[ext - 1] if ext > 0 else None},
        "segments": segments,
        "removed_frames": removed,
        "notes": {"readme": None, "note": None, "checkpoint_readme": None, "restart": restart_note,
                  "conversion": notes, "warnings": []},
        "contents": contents,
        "arrays": {
            **({"phi": {"dims": ["reim", "x", "s", "y"], "shape": [2, *light["layout.phi_shape"]], "dtype": "float32",
                        "pattern": "fields/phi/{index:06d}.f32.bin", "byte_order": "little"}} if phi_files else {}),
            **({"f": {"dims": ["reim", "species", "vpar", "mu", "s", "x", "y"], "shape": list(light["layout.df_shape"]),
                      "dtype": "float32", "encodings": sorted({f.split(".")[-2] for f in f_files}),
                      "pattern": "fields/f/{index:06d}.<enc>.bin", "byte_order": "little"}} if f_files else {}),
            **({"f_linear": {"shape": list(light["linear.files.shape"]), "dtype": "float32", "file": "linear/linear.bin"},
                "phi_linear": {"shape": list(light["linear.files.poten_shape"]), "dtype": "float32",
                               "file": "linear/linear_poten.bin"}} if has_linear else {}),
        },
        "npz": {_DIAG: describe(_DIAG), **({_LINEAR_DIAG: describe(_LINEAR_DIAG)} if has_linear else {})},
        "frames": [{"index": i, "t": t[i], "segment": 1 if len(segments) > 1 and i >= ext else 0, "source_frame": i,
                    "stored": bool(phi_files)} for i in range(T)],
        "restart": restart,
        "metadata": mirror,
    }
    if not has_linear:
        npz.pop(_LINEAR_DIAG)
    conditions = _conditions(config, light, run_id, mode)
    conditions["extra"] = f"{mode} run {run_id}; {T} frames, simulators " + ", ".join(s["simulator"] for s in segments)
    return conditions, manifest, npz


def _replace(path: str, write) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


def write_run(run_dir: str, metadata: dict, config: dict, pruned=None) -> dict:
    """Write the documents of the run folder ``run_dir`` whose frame, linear and restart files are in place.

    Args:
        run_dir: Run folder; its name is the run id.
        metadata: Flat metadata; a key without a place in :data:`TREE_PATHS` is refused.
        config: The config of the leg that wrote frame 0.
        pruned: Flat per-frame values of the frames a cut removed, or None.

    Returns:
        The manifest written.
    """
    unplaced = sorted(set(metadata) - set(TREE_PATHS))
    if unplaced:
        raise KeyError(f"{run_dir}: metadata keys without a place in the schema: {unplaced}")
    run_id = os.path.basename(os.path.normpath(run_dir))
    mode = "adiabatic" if int(metadata["n_species"]) == 1 else "kinetic"
    rcfg_path = os.path.join(run_dir, "restart", "config.yaml")
    rcfg = None
    if os.path.exists(rcfg_path):
        import yaml

        with open(rcfg_path) as fh:
            rcfg = yaml.safe_load(fh)
    created = None
    if os.path.exists(os.path.join(run_dir, "manifest.json")):
        with open(os.path.join(run_dir, "manifest.json")) as fh:
            created = json.load(fh)["provenance"].get("created")
    sets = {LIGHT: nest_metadata({k: v for k, v in metadata.items() if k not in LIGHT_DROP_KEYS}),
            FULL: nest_metadata(metadata), PRUNED: pruned}
    conditions, manifest, npz = run_documents(
        sets, run_id=run_id, mode=mode, files=run_files(run_dir), config=config, resume_config=rcfg,
        restart=restart_record(run_dir), created=created,
    )
    for file, arrays in npz.items():
        _replace(os.path.join(run_dir, file), lambda fh: np.savez_compressed(fh, **arrays))
    for name, doc in (("conditions.json", conditions), ("manifest.json", manifest)):
        # manifest.json goes last: it is the commit point of the frame
        _replace(os.path.join(run_dir, name), lambda fh: fh.write((json.dumps(_jsonable(doc), indent=1) + "\n").encode()))
    return manifest


def read_run(run_dir: str) -> tuple:
    """``(metadata, pruned, config)`` of a run folder: the flat full metadata set, the flat values of the frames
    a cut removed (or None) and the config of the leg that wrote frame 0."""
    with open(os.path.join(run_dir, "manifest.json")) as fh:
        man = json.load(fh)
    npz = {}
    sets = {}
    try:
        for src, target in man["provenance"]["key_map"].items():
            fname, _, key = src.partition(":")
            kind, _, rest = target.partition(":")
            if kind == "npz":
                file, _, k = rest.partition(":")
                if file not in npz:
                    npz[file] = np.load(os.path.join(run_dir, file))
                value = npz[file][k]
            else:
                value = man
                for part in rest.partition(":")[2].strip("/").split("/"):
                    value = value[part]
            node = sets.setdefault(fname, {})
            *parents, leaf = key.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[leaf] = value
    finally:
        for z in npz.values():
            z.close()
    return flatten_metadata(sets[FULL]), sets.get(PRUNED), man["command"]["configs"]["config.yaml"]
