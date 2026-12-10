"""Audit GKW collisions and test a closed velocity-space weak form at the SBP origin."""

import json

import numpy as np
from scipy.linalg import eigvalsh
from dataclasses import replace
from scipy.sparse import coo_matrix

from gyaradax.operators.collisions import (
    _build_stencil,
    _gamma_pair,
    _reference_log,
    _SHIFTS,
)
from prod import MAS, TMP, Z, setup


def emit(**row):
    print(json.dumps(row), flush=True)


def pair_coefficients(params, target, background, temperatures):
    reference = _reference_log(params, MAS, Z, temperatures, np.ones(2), 0.1)
    rate = float(_gamma_pair(
        params, Z[target], MAS[target], temperatures[target], 1.0,
        Z[background], MAS[background], temperatures[background], 1.0, 0.1, reference,
    ))
    speed = np.sqrt(temperatures / MAS)
    return rate, speed[target], speed[target] / speed[background], MAS[target] / MAS[background]


def uncut(geom, coeff, flags, closed=True):
    v, mu, magnetic = (geom[k] for k in ("vpgr", "mugr", "bn"))
    dp = float(geom["intvp"][0])
    dr = float(np.sqrt(2 * mu[1]) - np.sqrt(2 * mu[0]))
    stencil = np.asarray(_build_stencil(v, mu, magnetic, dp, dr, *coeff, *flags, closed))
    nv, nm = len(v), len(mu)
    i, j = np.indices((nv, nm))
    rows, cols, coeffs = [], [], []
    for values, (di, dj) in zip(stencil, _SHIFTS):
        ii, jj = i + di, j + dj
        inside = (ii >= 0) & (ii < nv) & (jj >= 0) & (jj < nm)
        rows.extend((i * nm + j)[inside])
        cols.extend((ii * nm + jj)[inside])
        coeffs.append(values[inside])
    return [coo_matrix((values, (rows, cols)), shape=(nv * nm,) * 2).tocsr()
            for values in np.concatenate(coeffs, axis=0).T]


def xu_correct(l, weight, energy, velocity, maxwell):
    moments = np.stack((velocity, energy - np.average(energy, weights=weight * maxwell)), axis=1)
    dual = maxwell[:, None] * moments
    return l - dual @ np.linalg.solve(moments.T @ (weight[:, None] * dual), (moments.T * weight) @ l)


def audit_metrics(l, mass, equilibrium):
    rate = l * np.sqrt(mass[:, None] / mass[None, :])
    sym = (rate + rate.T) / 2
    low = eigvalsh(sym, subset_by_index=[0, 0])[0]
    high = eigvalsh(sym, subset_by_index=[len(mass) - 1] * 2)[0]
    norm = np.linalg.norm(rate, np.inf)
    density = np.sqrt(mass) @ rate
    state = np.sqrt(mass) * equilibrium
    return (np.linalg.norm(density) / (norm * np.linalg.norm(np.sqrt(mass))),
            np.linalg.norm(rate @ state) / (norm * np.linalg.norm(state)),
            high, high / max(abs(low), abs(high)))


def audit():
    geom, params = setup("sbp_4_2", 19, 0.19)
    params = replace(params, coll_freq_override=True, coll_freq=0.1)
    v, mu, magnetic, dp, wm = (np.asarray(geom[k]) for k in ("vpgr", "mugr", "bn", "intvp", "intmu"))
    velocity = np.repeat(v, len(mu))
    for label, ta, bg, temp, flags, corrected, closed in (
        ("ion_self", 0, 0, TMP, (True, True, True), False, True),
        ("electron_self", 1, 1, TMP, (True, True, True), False, True),
        ("ion_self_xu", 0, 0, TMP, (True, True, True), True, True),
        ("ion_self_default_edge", 0, 0, TMP, (True, True, True), False, False),
        ("ion_pitch_only", 0, 0, TMP, (True, False, False), False, True),
        ("ion_radial_only", 0, 0, TMP, (False, True, True), False, True),
        ("equal_i_e", 0, 1, np.ones(2), (True, True, True), False, True),
        ("equal_e_i", 1, 0, np.ones(2), (True, True, True), False, True),
        ("unequal_i_e", 0, 1, TMP, (True, True, True), False, True),
        ("unequal_e_i", 1, 0, TMP, (True, True, True), False, True),
    ):
        coeff = pair_coefficients(params, ta, bg, temp)
        matrices = uncut(geom, coeff, flags, closed)
        data = []
        background_residual = []
        for i, b in enumerate(magnetic):
            energy = (v[:, None] ** 2 + 2 * b * mu).ravel()
            weight = (dp[:, None] * wm * b).ravel()
            fm = np.exp(-energy)
            l = matrices[i].toarray()
            if corrected:
                l = xu_correct(l, weight, energy, velocity, fm)
            l *= fm[None, :] / fm[:, None]
            data.append(audit_metrics(l, weight * fm, np.ones_like(fm)))
            if ta != bg and temp[ta] != temp[bg]:
                feq = np.exp(-energy * temp[ta] / temp[bg])
                background_residual.append(audit_metrics(l, weight * fm, feq / fm)[1])
        density, equilibrium, positive, relative = np.max(data, axis=0)
        row = dict(case=label, density=density, target_equilibrium=equilibrium,
                   growth=positive, growth_rel=relative)
        if background_residual:
            row["background_equilibrium"] = max(background_residual)
        emit(**row)


if __name__ == "__main__":
    audit()
