"""Resolve UKAEA decks and construct the selected parallel chain."""

import os
import time
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from gyaradax.core.params import gkparams_from_config, load_config
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.precompute import stage_coefficients
from gyaradax.operators.prepare.species import species_geometry
from gyaradax.solver.krylov import slice_ky_geometry

CASES = {"534": "k534_d1", "749": "k749_d4", "rv2": "rv2_000"}


def data_directory(variable):
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"Set {variable} to the directory containing the requested data")
    return Path(value).expanduser()


def study_directory():
    return data_directory("GYARADAX_UKAEA_ROOT") / "kinetic_rv1_datagen/studies/s_banding"


def source(case):
    if case == "rv2":
        archive = (
            data_directory("GYARADAX_UKAEA_ROOT") / "preprocessed_v2/kinetic/archive/kv2_00000"
        )
        return archive / "config.yaml", archive / "checkpoint/step_261516.npz"
    name = CASES[case]
    study = study_directory()
    return study / f"configs/eval/{name}.yaml", study / f"runs_eval/{name}/ckpt.npz"


def grid(case, n, scheme, ky=None):
    cfg = load_config(str(source(case)[0]))
    cfg.grid.ns = n
    cfg.geometry.sgr_dist = 1 / n
    p = gkparams_from_config(
        cfg,
        backend="jax",
        parallel_closure=scheme,
        mixed_precision=False,
        fused_linear=False,
        fused_bracket=False,
        linear_arith="fp64",
        non_linear=ky is None,
        adaptive_dt=False,
    )
    assert not (p.nlapar or p.nlbpar or p.adiabatic_electrons)
    if scheme != "native":
        p = replace(p, disp_par=0.0)
    g = species_geometry(compute_geometry_from_config(cfg), p)
    np.testing.assert_allclose(g["sgrid"], (np.arange(n) + 0.5) / n - 0.5, atol=1e-14)
    np.testing.assert_allclose(g["kxrh"], np.arange(-95, 96) * g["kxrh"][96], atol=1e-14)
    if ky is not None:
        g = slice_ky_geometry(g, ky)
        assert bool(g["krho"][0] == 0) == (ky == 0)
    return g, p


def central_chain(g):
    """Take the complete excited chain or the zonal pair and frozen origin."""
    labels = np.asarray(g["mode_label"])[:, 0]
    center = int(g["ixzero"])
    if float(g["krho"][0]) == 0:
        ix = np.arange(center - 1, center + 2)
    else:
        ix = np.flatnonzero(labels == labels[center])
    loc = np.full(len(labels) + 1, -1, dtype=np.int32)
    loc[ix] = np.arange(len(ix))
    block = {
        **g,
        "kxrh": g["kxrh"][ix],
        "ixzero": int(np.where(ix == g["ixzero"])[0][0]),
        "mode_label": g["mode_label"][ix],
    }
    for key in ("ixplus", "ixminus"):
        link = np.asarray(g[key])[ix]
        assert np.all((link < 0) | (loc[link] >= 0))
        block[key] = jnp.asarray(loc[link])
    # The SBP operator reads the reciprocal links directly.
    for key in ("pos_par_grid_class", "kx_shift", "s_shift", "valid_shift"):
        block.pop(key, None)
    return block, ix


def setup(case, n, scheme, ky):
    start = time.monotonic()
    g, p = grid(case, n, scheme, ky)
    if ky is not None:
        g, _ = central_chain(g)
    pre = stage_coefficients(g, p)
    sbp = pre.sbp
    size = sum(
        table.nbytes
        for table in (sbp.mu_basis, sbp.face_correction, sbp.face_even_odd)
        if table is not None
    )
    print(
        "grid", case, n, ky, scheme, "face MiB", size / 2**20, "seconds", time.monotonic() - start
    )
    return g, p, pre


def archived(ky):
    stem = study_directory() / "runs_lin/cause534_ns18_d1"
    df = np.load(str(stem) + "_df.npy", mmap_mode="r")
    return jnp.asarray(df[..., ky : ky + 1], dtype=jnp.complex128)
