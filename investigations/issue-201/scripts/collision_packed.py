"""Pack the equal-temperature entropy flux into the investigation solver's nine shifts."""
import numpy as np
import jax.numpy as jnp

from collision_entropy import flux_rows
from gyaradax.operators import collisions as col


def packed_coefficients(geom, p):
    if not (p.adiabatic_electrons and p.coll_pitch_angle and p.coll_en_scatter == p.coll_friction
            and np.all(np.asarray(p.tmp) == 1) and np.all(np.asarray(p.vthrat) == 1)
            and (p.coll_bg_tmp is None or np.all(np.asarray(p.coll_bg_tmp) == p.tmp))):
        raise ValueError("This investigation covers the PR 43 equal-temperature ion decks")
    x, mu, bn = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn"))
    rates = np.asarray(col.collision_frequencies(p)[1])[0]
    scales = [1.] if p.coll_bg_vthrat is None else 1 / np.asarray(p.coll_bg_vthrat)
    restore = p.coll_mom_conservation or p.coll_ene_conservation
    if restore and len(rates) > 1 and not all(
        np.asarray(getattr(p, "coll_bg_" + key))[0] == getattr(p, key)
        for key in ("mas", "signz", "tmp", "de", "vthrat")
    ):
        raise ValueError("Xu restoration requires the self species first in this deck")
    planes, self_planes = [], []
    for B in bn:
        r = np.sqrt(2 * B * mu)
        fm = np.exp(-x[:, None]**2 - r**2) / np.pi**1.5
        w = np.outer(geom["intvp"], geom["intmu"]) * B
        matrices = []
        for rate, scale in zip(rates, scales, strict=True):
            rows = flux_rows(x, r, rate, scale, p.coll_en_scatter, p.coll_mass_conserve)
            matrices.append(rows.T @ rows)
        def pack(matrix):
            m = matrix.multiply((-1/w.ravel())[:, None]).multiply(1/fm.ravel()).tocoo()
            out = np.zeros((len(col._SHIFTS), *fm.shape))
            i, j = np.unravel_index(m.row, fm.shape)
            u, v = np.unravel_index(m.col, fm.shape)
            for k, (di, dj) in enumerate(col._SHIFTS):
                mask = (u-i == di) & (v-j == dj)
                out[k, i[mask], j[mask]] = m.data[mask]
            return out
        planes.append(pack(sum(matrices)))
        if restore and len(rates) > 1:
            self_planes.append(pack(matrices[0]))
    out = {"coll_stencil": jnp.asarray(np.stack(planes, axis=-1))}
    if restore:
        out.update(col._precompute_conservation(geom, p, x, mu, bn))
    if self_planes:
        out["coll_self_stencil"] = jnp.asarray(np.stack(self_planes, axis=-1))
    return out
