"""Instantaneous field-free work of orbit-matched and native parallel damping."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix
from zonal_reference import gyaradax_setup

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import linear_precompute


def orbit_faces(v, mu, b, mass, kappa):
    """Build sqrt(weight) times the jumps on a periodic piecewise-linear B mesh."""
    nv, nm, ns = mass.shape
    ids = np.arange(mass.size).reshape(mass.shape)
    rows, cols, coeff = [], [], []
    outside_brackets = []
    mirror_pairs = []
    anchors = []
    face_mass = mass * kappa
    offset = 0

    def add(source, destinations, interpolation, outside=False, mirror=False):
        nonlocal offset
        n = len(source)
        if not n:
            return
        scale = np.sqrt(face_mass.ravel()[source])
        row = np.arange(offset, offset + n)
        rows.extend([row, np.broadcast_to(row[:, None], destinations.shape).ravel()])
        cols.extend([source, destinations.ravel()])
        coeff.extend([scale, (-scale[:, None] * interpolation).ravel()])
        outside_brackets.append(np.broadcast_to(outside, (n,)))
        mirror_pairs.append(np.full(n, mirror))
        anchors.append(source)
        offset += n

    for s in range(ns):
        lo, hi = sorted((s, (s + 1) % ns), key=lambda k: b[k])
        for m in range(nm):
            rise = 2 * mu[m] * (b[hi] - b[lo])
            for sign in (-1, 1):
                branch = np.flatnonzero(sign * v > 0)
                branch = branch[np.argsort(abs(v[branch]))]
                speed = abs(v[branch])
                # A ray launched from the lower-B node that turns inside this
                # interval returns there on the opposite leg at equal energy.
                turned = branch[speed**2 < rise]
                if sign == 1:  # each reflected pair contributes once
                    add(ids[turned, m, lo], ids[nv - 1 - turned, m, lo, None],
                        np.ones((len(turned), 1)), mirror=True)
                # All other jumps are anchored at the higher-B node. Only the
                # common velocity domain has two traces. Both probes vanish at its top.
                target = np.sqrt(speed**2 + rise)
                trapped_hi = speed**2 < 2 * mu[m] * (b.max() - b[hi])
                trapped_lo = speed**2 < 2 * mu[m] * (b.max() - b[lo])
                for trapped in (True, False):
                    mask = (trapped_hi == trapped) & (target <= speed[-1])
                    if not np.any(mask):
                        continue
                    pool = branch[trapped_lo == trapped]
                    if not len(pool):
                        raise ValueError("unresolved orbit branch on low-field side")
                    x = abs(v[pool])
                    t = target[mask]
                    order = min(4, len(pool))
                    start = np.clip(np.searchsorted(x, t) - order // 2, 0, len(pool) - order)
                    nodes = start[:, None] + np.arange(order)
                    xn = x[nodes]
                    weights = np.ones_like(xn)
                    for i in range(order):
                        for j in range(order):
                            if i != j:
                                weights[:, i] *= (t - xn[:, j]) / (xn[:, i] - xn[:, j])
                    add(ids[branch[mask], m, hi], ids[pool[nodes], m, lo], weights,
                        outside=(t < x[0]) | (t > x[-1]))
    jumps = coo_matrix((np.concatenate(coeff), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(offset, mass.size)).tocsr()
    return jumps, np.concatenate(outside_brackets), np.concatenate(mirror_pairs), np.concatenate(anchors)


def transition_probes(v, mu, b):
    """Stationary and alternating probes on both sides of the separatrix."""
    energy = v[:, None, None]**2 + 2 * mu[None, :, None] * b
    boundary = energy - 2 * mu[None, :, None] * b.max()
    thermal = np.where(energy < 12, np.exp(-energy-energy/np.maximum(12-energy, 1e-10)), 0.)
    stationary = thermal * (1 + .5 * np.tanh(boundary / .05))
    assert not stationary[[0, -1]].any()
    checker = stationary * (-1.)**np.arange(len(b)) * np.sign(v)[:, None, None]
    eta = boundary / (2 * mu[None, :, None] * np.ptp(b))
    bands = {"barely_trapped": (eta >= -.25) & (eta < 0),
             "barely_passing": (eta >= 0) & (eta < .25)}
    return stationary, checker, bands


def measure():
    g, p = gyaradax_setup("long", fine=True, nmu=24)
    off = replace(p, disp_par=0.)
    native, undamped = (linear_precompute(g, params) for params in (p, off))
    ops = create_ops(native, backend="jax", mixed_precision=False)
    assert np.all(np.asarray(native["par_stencil_class"]) == 2)
    v, mu, b = map(np.asarray, (g["vpgr"], g["mugr"], g["bn"]))
    np.testing.assert_allclose(v, -v[::-1])
    stationary, checker, bands = transition_probes(v, mu, b)
    mass = np.asarray(2*b*g["ints"]*g["intmu"][None, :, None]*g["intvp"][:, None, None]
                      / native["fmaxwl"][..., 0, 0])
    kappa = np.asarray(native["abs_dum2_par"][..., 0, 0] / (12 * g["sgr_dist"]))
    face, outside, mirror, anchors = orbit_faces(v, mu, b, mass, kappa)
    retained = ~outside
    assert np.all(retained[mirror])
    bracketed = face[retained]
    # Coverage counts through-going launch samples on individual faces.
    # Reflected pairs are exact and have a different launch node.
    anchor_weight = (mass * stationary**2).ravel()[anchors]
    checker_work = (face @ checker.ravel())**2
    coverage = []
    for band, band_mask in {"all": np.ones_like(checker, dtype=bool), **bands}.items():
        mask = ~mirror & band_mask.ravel()[anchors]
        kept = mask & retained
        coverage.append((band, mask.sum(), kept.sum(), kept.sum() / mask.sum(),
                         anchor_weight[kept].sum() / anchor_weight[mask].sum(),
                         checker_work[kept].sum() / checker_work[mask].sum()))
    zero, = np.flatnonzero(np.asarray(g["kxrh"]) == 0)
    mode = jnp.asarray(g["kxrh"] == 0, dtype=jnp.complex128)[None, :, None]
    phi = jnp.zeros((len(b), mode.shape[1], 1), dtype=mode.dtype)
    rows = []
    scales = {}
    probes = {"alternating": checker, "stationary": stationary}
    probes.update({f"alternating_{band}": checker * mask for band, mask in bands.items()})
    for name, f in probes.items():
        state = f[..., None, None] * mode
        delta = np.asarray((ops.linear_rhs(state, phi, g, p, native) -
                            ops.linear_rhs(state, phi, g, off, undamped))[..., zero, 0]).real
        def second(x):
            return np.roll(x, 1, axis=-1) + np.roll(x, -1, axis=-1) - 2*x
        np.testing.assert_allclose(delta, -kappa*second(second(f)), atol=5e-14)
        norm = np.sum(mass*f*f)
        native_rate = -np.sum(mass*f*delta) / norm
        rows.append((name, "native", 1., native_rate, np.sqrt(np.sum(mass*delta**2)/norm),
                     "", ""))
        for label, matrix, extrapolated, reflected in (
            ("orbit", face, outside, mirror),
            ("bracketed", bracketed, outside[retained], mirror[retained]),
        ):
            jump = matrix @ f.ravel()
            tendency = -(matrix.T @ jump).reshape(f.shape) / mass
            work = jump @ jump
            rate = -np.sum(mass*f*tendency) / norm
            np.testing.assert_allclose(rate, work / norm, rtol=2e-8, atol=1e-18)
            if name == "alternating":
                assert min(native_rate, rate) > 0
                scales[label] = native_rate / rate
            factor = scales[label]
            rows.append((name, label, factor, rate*factor,
                         factor*np.sqrt(np.sum(mass*tendency**2)/norm),
                         np.sum(jump[extrapolated]**2)/work, np.sum(jump[reflected]**2)/work))
    return rows, coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("coverage", type=Path)
    args = parser.parse_args()
    rows, coverage = measure()
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["probe", "operator", "multiplier", "normalized_loss", "relative_rhs_l2",
                         "extrapolated_work_fraction", "mirror_work_fraction"])
        writer.writerows(rows)
    with args.coverage.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["pitch_band", "eligible_crossing_rows", "bracketed_crossing_rows",
                         "row_fraction", "probe_norm_fraction", "unscaled_checker_work_fraction"])
        writer.writerows(coverage)
