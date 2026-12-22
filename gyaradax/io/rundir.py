"""Run-directory output: diagnostic histories, restart snapshots, run metadata."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, cast

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import GKParams
from gyaradax.core.state import GKPre, GKState
from gyaradax.diagnostics.diag import phi_spectra
from gyaradax.diagnostics.fluxes import _compute_em_fluxes_arr


def load_run(run, fields=("fluxes", "ky_spec", "kx_spec", "growth")):
    """Load available histories on their own time axes. Fluxes have an explicit species axis."""
    if isinstance(run, Mapping):
        return run
    data = {}
    for key in fields:
        name = key.replace("_spec", "spec")
        try:
            with np.load(Path(run) / f"{name}.npz") as archive:
                values = archive[key]
                if key == "fluxes" and values.ndim == 2:
                    values = values[:, None, :]
                data[key] = values
                data["time" if key == "fluxes" else key + "_time"] = archive["time"]
        except FileNotFoundError:
            continue
    return data


def window_mask(t, window, *, tolerance=1e-9):
    """Samples in a closed physical time interval, allowing for timestamp roundoff."""
    t = np.asarray(t)
    return (t >= window[0] - tolerance) & (t <= window[1] + tolerance)


def _append_history(path, rows):
    """Replace overlapping rows on resume, preserving earlier indexed samples."""
    if os.path.exists(path):
        with np.load(path) as previous:
            if set(previous.files) != rows.keys():
                raise ValueError(f"Unexpected diagnostic columns in {path}")
            keep = previous["step"] < rows["step"][0]
            rows = {k: np.concatenate((previous[k][keep], v)) for k, v in rows.items()}
    np.savez(path, **rows)


def save_dumps(
    output_dir: str,
    df: jnp.ndarray,
    phi: jnp.ndarray,
    fluxes: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | jnp.ndarray,
    state: GKState,
    geometry: Dict[str, jnp.ndarray],
    *,
    params: GKParams,
    pre: GKPre,
    save_dumps: bool = True,
    dt_info: Any = None,
    block_start_step: int = 0,
    block_start_time: float = 0.0,
    snapshot_f32: bool = False,
):
    """Append one block's diagnostics to the run directory and optionally write a snapshot.

    Appends to ``fluxes.npz``, ``kyspec.npz``, ``kxspec.npz``, ``growth.npz`` and
    ``fluxes_em.npz`` (zeros for electrostatic runs). With ``dt_info`` it also appends the
    per-step ``dt_history.npz`` (step, time, dt_used, dt_nl, dt_lin, dt_input).

    Args:
        output_dir: Run directory.
        df: Distribution.
        phi: Potential.
        fluxes: Fluxes of ``df``.
        state: GKState.
        geometry: Geometry dict.
        params: Run parameters for the EM fluxes.
        pre: Precomputed coefficients for the EM fluxes.
        save_dumps: Write the restart snapshot ``step_NNNNNN.npz``.
        dt_info: Per-step timestep diagnostics of the block, or None.
        block_start_step: First step of the block.
        block_start_time: Time at the start of the block.
        snapshot_f32: Store df and phi as complex64 in the snapshot.
    """
    os.makedirs(output_dir, exist_ok=True)

    ky_spec, kx_spec = phi_spectra(phi, geometry)

    fluxes_arr = np.asarray(fluxes)
    em_fluxes_arr = _compute_em_fluxes_arr(df, geometry, params, pre, fluxes_arr.shape)
    common = {"step": np.asarray(state.step)[None], "time": np.asarray(state.time)[None]}
    for name, key, value in (
        ("fluxes", "fluxes", fluxes_arr),
        ("fluxes_em", "fluxes_em", em_fluxes_arr),
        ("kxspec", "kx_spec", kx_spec),
        ("kyspec", "ky_spec", ky_spec),
        ("growth", "growth", state.last_growth_rate),
    ):
        path = os.path.join(output_dir, f"{name}.npz")
        _append_history(path, {key: np.asarray(value)[None], **common})

    if dt_info is not None:
        dt_used = np.asarray(dt_info["dt_used"]).reshape(-1)
        dt_nl = np.asarray(dt_info["dt_nl"]).reshape(-1)
        dt_lin = np.asarray(dt_info["dt_lin"]).reshape(-1)
        dt_input = float(np.asarray(dt_info["dt_input"]))
        n = int(dt_used.shape[0])
        if n > 0:
            # cumulative time within the block; step is the absolute step at
            # the END of each substep.
            step_arr = (
                np.asarray(block_start_step, dtype=np.int64) + 1 + np.arange(n, dtype=np.int64)
            )
            time_arr = float(block_start_time) + np.cumsum(dt_used)
            dt_input_arr = np.full((n,), dt_input, dtype=np.float64)
            _append_history(
                os.path.join(output_dir, "dt_history.npz"),
                {
                    "step": step_arr,
                    "time": time_arr,
                    "dt_used": dt_used.astype(np.float64),
                    "dt_nl": dt_nl.astype(np.float64),
                    "dt_lin": dt_lin.astype(np.float64),
                    "dt_input": dt_input_arr,
                },
            )

    if save_dumps:
        ckpt_name = f"step_{int(state.step):06d}.npz"
        path = os.path.join(output_dir, ckpt_name)
        # halve on-disk size: 5D df/phi to complex64, diagnostics stay f64
        df_out = np.asarray(df)
        phi_out = np.asarray(phi)
        if snapshot_f32:
            df_out = df_out.astype(np.complex64)
            phi_out = phi_out.astype(np.complex64)
        checkpoint: dict[str, Any] = {
            "df": df_out,
            "phi": phi_out,
            "fluxes": fluxes_arr,
            "time": np.array(state.time),
            "step": np.array(state.step),
            "accumulated_norm_factor": np.array(state.accumulated_norm_factor),
            "window_elapsed": np.array(state.window_elapsed),
            "window_start_amp": np.array(state.window_start_amp),
            "last_growth_rate": np.array(state.last_growth_rate),
            "kx_spec": np.asarray(kx_spec),
            "ky_spec": np.asarray(ky_spec),
        }
        np.savez(path, **cast(Any, checkpoint))


def save_run_metadata(output_dir: str, config: Any, geometry: Dict[str, Any]) -> None:
    """Write ``config.yaml`` and ``geometry.pkl`` into a run directory.

    They hold what GKW keeps in ``input.dat`` and ``geom.dat``: the run config and
    the full geometry dict, with JAX arrays converted to numpy.

    Args:
        output_dir: Run directory.
        config: Effective run config.
        geometry: Geometry dict.
    """
    import pickle

    from omegaconf import OmegaConf

    os.makedirs(output_dir, exist_ok=True)
    if config is not None:
        cfg = config if OmegaConf.is_config(config) else OmegaConf.create(config)
        OmegaConf.save(cfg, os.path.join(output_dir, "config.yaml"))

    np_geom: Dict[str, Any] = {}
    for key, value in geometry.items():
        try:
            np_geom[key] = np.asarray(value)
        except Exception:
            np_geom[key] = value  # keep non-array metadata (labels, classes) as-is
    with open(os.path.join(output_dir, "geometry.pkl"), "wb") as handle:
        pickle.dump(np_geom, handle)


def load_checkpoint(path: str) -> Dict[str, Any]:
    """Load a .npz checkpoint into a dictionary of arrays."""
    with np.load(path) as data:
        return {k: jnp.array(v) for k, v in data.items()}


def print_params(params, grid_shape=None):
    """Print the main GKParams fields, grouped, and optionally the grid shape.

    Args:
        params: Run parameters.
        grid_shape: Shape of the distribution, or None.
    """
    d = vars(params)

    solver_keys = [
        "dt",
        "naverage",
        "non_linear",
        "adaptive_dt",
        "fac_dtim_est",
        "fac_dtim_nl",
        "finit",
        "adiabatic_electrons",
        "mixed_precision",
        "parallel_closure",
    ]
    dissipation_keys = ["disp_vp", "disp_x", "disp_y", "idisp"]
    if params.parallel_closure == "native":
        d = d | {"disp_par": params.numerics.parallel_disp}
        dissipation_keys.insert(0, "disp_par")
    else:
        d = d | {
            "sbp_disp": params.numerics.parallel_disp,
            "sbp_origin": params.numerics.parallel.origin.value,
        }
        solver_keys.append("sbp_origin")
        dissipation_keys[:0] = ["sbp_damping", "sbp_disp"]
    species_keys = ["rlt", "rln", "mas", "tmp", "de", "signz", "vthrat"]
    geometry_keys = ["shat", "q", "eps", "signB"]
    grid_keys = ["kxmax", "kymax"]

    def _fmt(v):
        if hasattr(v, "shape") and v.shape:
            return "[" + ", ".join(f"{float(x):.6g}" for x in np.asarray(v).flat) + "]"
        elif isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    def _section(title, keys):
        print(f"  {title}:")
        for k in keys:
            if k in d:
                print(f"    {k:<24s} {_fmt(d[k])}")

    _section("solver", solver_keys)
    _section("dissipation", dissipation_keys)
    _section("species", species_keys)
    _section("geometry", geometry_keys)
    _section("grid", grid_keys)

    if grid_shape is not None:
        labels = ["nvpar", "nmu", "ns", "nkx", "nky"]
        if len(grid_shape) == 6:
            labels = ["nsp"] + labels
        dims = ", ".join(f"{name}={s}" for name, s in zip(labels, grid_shape))
        print(f"  grid shape: {dims}")

    print("=" * 88)
