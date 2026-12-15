"""Small deterministic inputs and numerical comparisons for solver tests."""

import os

import numpy as np


def rel_max(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def rel_l2(pred, ref, eps=1e-30):
    """relative l2 error between two arrays."""
    return float(
        np.linalg.norm(np.asarray(pred) - np.asarray(ref)) / (np.linalg.norm(np.asarray(ref)) + eps)
    )


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def config_path(name):
    """Path of a packaged config, given relative to configs/."""
    return os.path.join(REPO_ROOT, "configs", name)


def noisy_case(cfg_name, grid, overrides=None, seed=0, **param_kw):
    """(df, geometry, params, state) for a repo config on a reduced grid with analytic geometry.

    ``param_kw`` goes to ``gkparams_from_config``, ``overrides`` replaces fields afterwards;
    df gets a seeded 1e-4 complex perturbation so every mode and species is exercised.
    """
    from dataclasses import replace

    import jax
    import jax.numpy as jnp

    from gyaradax.core.params import gkparams_from_config, load_config
    from gyaradax.geometry import compute_geometry_from_config
    from gyaradax.solver.prepare import gk_init

    cfg = load_config(config_path(cfg_name))
    for key, value in grid.items():
        cfg.grid[key] = value
    params = replace(gkparams_from_config(cfg, **param_kw), **(overrides or {}))
    geometry = compute_geometry_from_config(cfg)
    df, geometry, state = gk_init(geometry, params)
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    noise = jax.random.normal(k1, df.shape) + 1j * jax.random.normal(k2, df.shape)
    return (df + 1e-4 * noise).astype(jnp.complex128), geometry, params, state
