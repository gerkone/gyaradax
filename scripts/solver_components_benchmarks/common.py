"""Shared utilities for solver component benchmarks.

Usage in each bench_*.py:
    from common import load_setup, measure_component, check_accuracy
"""

import os
from dataclasses import replace
from pathlib import Path

# ── must be imported after CUDA_VISIBLE_DEVICES is set by the caller ────────
import jax
import jax.numpy as jnp
import numpy as np
from _benchmark import time_calls
from _runtime_config_loader import COMPONENT_CONFIG

from gyaradax.backends import create_ops

BASELINES_DIR = Path(__file__).parent / "baselines"


# ── Setup ────────────────────────────────────────────────────────────────────


def load_setup(
    config_path: str = COMPONENT_CONFIG,
    mixed_precision: bool = False,
):
    """Load real solver state from config + K-file checkpoint.

    Returns
    -------
    df   : jnp.ndarray  (nv, nmu, ns, nkx, nky) complex128, adiabatic 5D slice
    geom : dict
    params : GKParams
    pre  : GKPre  (linear_precompute output)
    """
    from gyaradax import load_config, load_geometry
    from gyaradax.core.params import gkparams_from_config
    from gyaradax.geometry import compute_geometry_from_config
    from gyaradax.io.gkw import K_files
    from gyaradax.solver.prepare import prepare_solver

    cfg = load_config(config_path)
    params = gkparams_from_config(cfg, mixed_precision=mixed_precision)

    data_dir = getattr(cfg.run, "data_dir", None)
    if data_dir and os.path.exists(os.path.join(data_dir, "geom.dat")):
        geom = load_geometry(data_dir)
    else:
        geom = compute_geometry_from_config(cfg)

    solver = prepare_solver(geom, params)
    dumps = K_files(data_dir) if data_dir and os.path.isdir(data_dir) else []
    state = solver.load_gkw(os.path.join(data_dir, dumps[0])) if dumps else solver.initialize()
    df, geom, pre = state.df, solver.geometry, solver.pre

    print(f"  device   : {jax.devices()[0].device_kind}")

    # for adiabatic: df is 5D (nv, nmu, ns, nkx, nky)
    # for kinetic:   df is 6D (nsp, nv, nmu, ns, nkx, nky); squeeze species=0 when needed
    print(f"  df shape : {df.shape}  dtype: {df.dtype}")
    return df, geom, params, pre


def backend_cases(pre, params, *, backend=None, z2z=False):
    """Only JAX supports the alternate FFT layout."""
    for name in (backend,) if backend else ("jax", "cuda"):
        for alternate in (False, True) if z2z and name == "jax" else (False,):
            settings = replace(params, backend=name, use_z2z=alternate)
            try:
                ops = create_ops(pre, settings)
            except RuntimeError as exc:
                if backend or name != "cuda":
                    raise
                print(f"  [SKIP] CUDA unavailable: {exc}")
                continue
            mode = "cuFFTDx" if name == "cuda" else ("Z2Z" if alternate else "R2C")
            yield name, mode, settings, ops


def measure_component(label, fn, *args):
    mean, std = time_calls(fn, *args)
    print(f"  {label}  {mean:.3f} ± {std:.3f} ms")
    return mean


def measure_stencil(label, fn, *inputs):
    """Time one or both JAX outputs. CUDA applies these stencils inside the fused RHS."""
    mean_ms, _ = time_calls(fn, *inputs)
    print(f"  {label} [JAX] {mean_ms:7.3f} ms")


def full_stencil(pre, table) -> jnp.ndarray:
    """Expand a per-class stencil table to (9, ..., s, kx, ky)."""
    cls = pre.native.par_stencil_class
    s_idx = jnp.arange(cls.shape[0])[:, None, None]
    return jnp.moveaxis(table[..., s_idx, cls, :], -1, 0)


def check_accuracy(out: jnp.ndarray, baseline_path: str | Path, key: str) -> None:
    """Compare output against saved baseline; print rel_l2."""
    path = Path(baseline_path)
    if not path.exists():
        print(f"  [SKIP] baseline not found: {path} — run generate_baselines.py first")
        return
    with np.load(path) as data:
        ref = jnp.array(data[key])
    rel_l2 = float(jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref))
    status = "OK" if rel_l2 < 1e-10 else "FAIL"
    print(f"  accuracy [{status}] rel_l2 = {rel_l2:.3e}  (vs {path.name}:{key})")
