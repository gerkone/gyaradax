"""Small kinetic case shared by the two Ozaki slice experiments."""

from pathlib import Path

import numpy as np

from gyaradax import gkparams_from_config, load_config, prepare_solver
from gyaradax.geometry import compute_geometry_from_config


def stencil_case():
    config = Path(__file__).resolve().parents[3] / "configs/kinetic/nonlinear/benchmark.yaml"
    cfg = load_config(str(config))
    cfg.grid.update(dict(nvpar=16, nmu=4, ns=16, nkx=15, nky=5))
    params = gkparams_from_config(
        cfg, backend="jax", parallel_closure="native", finit="gnoise", amp_init=1e-3
    )
    solver = prepare_solver(compute_geometry_from_config(cfg), params)
    start = solver.initialize(seed=0)
    evolved = solver.run(start, steps=300).state.df
    return solver.pre.native, np.asarray(start.df), np.asarray(evolved)


def taps(native, field):
    """Gather the five central parallel stencil taps, including twist and shift."""
    tab = np.asarray(native.streaming.s_upar_tab)
    classes = np.asarray(native.par_stencil_class)
    s_shift = np.asarray(native.s_shift)
    kx_shift = np.asarray(native.kx_shift)
    valid = np.asarray(native.valid_shift)
    ns, _, nky = field.shape[-3:]
    ky = np.arange(nky)[None, None, :]
    s = np.arange(ns)[:, None, None]
    fields, coefficients = [], []
    for i in range(2, 7):
        shifted = field[..., s_shift[i], kx_shift[i], ky]
        fields.append(np.where(valid[i], shifted, 0.0))
        coefficients.append(np.broadcast_to(tab[..., s, classes, i], field.shape))
    return np.stack(coefficients, -1), np.stack(fields, -1)
