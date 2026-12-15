"""Offline calibration of characteristic SBP damping on periodic slab grids."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm, svdvals
from scipy.optimize import root
from scipy.special import i0e, j0

from gyaradax.core.config import ParallelClosure
from gyaradax.geometry.grids import _build_velocity_grids
from gyaradax.operators import sbp_parallel as sp
from verification import wave_theory as wt

TURN = 2 * np.arcsin((3 / 8) ** 0.25)
STRENGTHS = (0.0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2)


@dataclass
class Kinetic:
    drive: float
    mu: int
    speed: np.ndarray
    read: np.ndarray
    inject: np.ndarray
    lift: np.ndarray


def spatial(n):
    """Periodic spatial matrices in the Euclidean representation of the SBP norm."""
    w = sp.block_weights(ParallelClosure.SBP_4_2_LINKED, n)
    link = jnp.zeros((1, 1), dtype=int)
    block = sp._parallel_stencil(ParallelClosure.SBP_4_2_LINKED, w, link, link)
    basis = jnp.eye(n)[:, :, None, None]
    d = np.asarray(sp._derivative(basis, block))[:, :, 0, 0].T
    third = np.asarray(sp._third(basis, block))[:, :, 0, 0].T
    scale = np.sqrt(w)
    return d * scale[:, None] / scale, (third.T @ third) / (64 * scale[:, None] * scale)


def gain(n, strengths, crossings=10):
    """Scalar finite-time screen. The horizon is a diagnostic only."""
    d, r = spatial(n)
    scale = np.sqrt(sp.block_weights(ParallelClosure.SBP_4_2_LINKED, n))
    theta = 2 * np.pi * np.fft.fftfreq(n)
    waves = scale[:, None] * np.exp(1j * np.outer(np.arange(n), theta))
    high = np.linalg.qr(waves[:, abs(theta) >= TURN])[0]
    for eps in strengths:
        prop = expm(-crossings * (d + eps * r))
        yield {
            "strength": eps,
            "gain": float(svdvals(prop @ high)[0]),
            "loss": float(1 - np.linalg.norm(prop @ waves[:, 1]) ** 2 / n),
        }


def characteristics(nv, mu, drive):
    """Compress to one field-coupled mu direction per velocity, then split speeds."""
    if nv < 4 or nv % 2 or mu < 2 or not np.isfinite(drive):
        raise ValueError("Use an even velocity grid and a finite drive")
    point = wt.model("K4", drive=drive)
    v, m, dv, dm = map(np.asarray, _build_velocity_grids(nv, mu, 4.0))
    k = point.k
    energy = v[:, None] ** 2 + 2 * m
    weights = (
        dv[:, None]
        * dm
        * np.exp(-energy)
        * j0(k * np.sqrt(2 * m)) ** 2
        / (np.pi**1.5 * (2 - i0e(k**2 / 2)))
    )
    q = np.sqrt(weights.sum(axis=1))
    source = 1j * k * point.species[0][-1] * (weights * (energy - 1.5)).sum(axis=1) / q
    h = np.eye(nv) + np.outer(q, q) / (1 + np.sqrt(1 + q @ q))
    speed, vectors = np.linalg.eigh((h * v) @ h)
    read = q @ vectors / np.sqrt(1 + q @ q)
    inject = vectors.T @ h @ source
    return Kinetic(drive, mu, speed, read, inject, np.linalg.solve(h, vectors) / q[:, None])


def response(d, r, eps, kinetic, parity):
    """Eliminate streaming analytically for each sign. Solve only for phi."""
    n = len(d)
    v, coupling = kinetic.speed, kinetic.read * kinetic.inject
    plus = v > 0
    # +/- speed pairs have equal field residues and reflected spatial blocks.
    a, vec = np.linalg.eig(-(d + eps * r) * n / (2 * np.pi))
    basis = (np.eye(n) + parity * np.eye(n)[::-1])[:, : n // 2] / np.sqrt(2)
    left = 2 * basis.T @ vec
    right = np.linalg.solve(vec, basis)
    poles = v[plus, None] * a

    def matrix(lam):
        diagonal = coupling[plus] @ (1 / (lam - poles))
        return np.eye(n // 2) - (left * diagonal) @ right

    return matrix, basis


def residual(matrix, target):
    """Inverse projected resolvent, tracking the SBP branch through nearby poles."""
    # the bordered solve stays regular at a simple pole with nonzero target overlap
    n = len(target)
    bordered = np.empty((n + 1, n + 1), dtype=complex)
    bordered[:n, :n] = matrix
    bordered[:n, n] = -target
    bordered[n, :n] = target.conj()
    bordered[n, n] = 0
    rhs = np.zeros(n + 1)
    rhs[n] = 1
    z = np.linalg.solve(bordered, rhs)[n]
    return z.real, z.imag


def pole(d, r, kinetic, parity, eps, omega, target):
    matrix, basis = response(d, r, eps, kinetic, parity)
    fit = root(lambda x: residual(matrix(complex(*x)), target), [0.0, -omega], tol=1e-11)
    lam = complex(*fit.x)
    _, s, vh = np.linalg.svd(matrix(lam))
    mode = vh[-1].conj()
    if s[-1] > 1e-8 or abs(np.vdot(target, mode)) < 0.8:
        raise ValueError("Lost the ITG pole during continuation")
    return lam, basis @ mode


def branch(d, r, kinetic, parity, guess, initial_strength, vector):
    """Locate a neutral ITG pole at unknown real frequency and strength."""
    n = len(d)
    _, basis = response(d, r, initial_strength, kinetic, parity)
    target = basis.T @ vector
    target /= np.linalg.norm(target)

    def evaluate(x):
        matrix, _ = response(d, r, x[1], kinetic, parity)
        return residual(matrix(-1j * x[0]), target)

    fit = root(evaluate, [guess, initial_strength], tol=1e-11)
    freq, eps = fit.x
    matrix, basis = response(d, r, eps, kinetic, parity)
    _, s, vh = np.linalg.svd(matrix(-1j * freq))
    phi = (basis @ vh[-1].conj()) / np.sqrt(sp.block_weights(ParallelClosure.SBP_4_2_LINKED, n))
    power = abs(np.fft.fft(phi)) ** 2
    high = abs(np.fft.fftfreq(n) * 2 * np.pi) >= TURN
    fraction = power[high].sum() / power.sum()
    if not (
        s[-1] < 1e-8 and eps > 0 and fraction > 0.5 and abs(np.vdot(target, vh[-1].conj())) > 0.8
    ):
        raise ValueError(
            f"Unresolved marginal branch {n=} {parity=} {fit.x=} residual={s[-1]} high={fraction}"
        )
    before, after = [
        pole(d, r, kinetic, parity, eps * scale, freq, target)[0].real for scale in (0.95, 1.05)
    ]
    if not before > 0 > after:
        raise ValueError("Neutral pole does not cross from growth to decay")
    return {
        "parity": parity,
        "threshold": float(eps),
        "omega": float(freq),
        "high": float(fraction),
        "residual": float(s[-1]),
        "below": before,
        "above": after,
    }


def marginal(n, kinetic):
    if n % 2:
        raise ValueError("Reflection reduction requires even ns")
    drive = kinetic.drive
    d, r = spatial(n)
    k, eig = np.linalg.eigh(-1j * d * n / (2 * np.pi))
    high = abs(np.fft.fftfreq(n) * 2 * np.pi) >= TURN
    scale = np.sqrt(sp.block_weights(ParallelClosure.SBP_4_2_LINKED, n))
    for j in np.flatnonzero(k > 1e-8):
        power = abs(np.fft.fft(eig[:, j] / scale)) ** 2
        if power[high].sum() > 0.5 * power.sum():
            break
    else:
        raise ValueError("No high-frequency branch")
    if k[j] >= drive:
        raise ValueError("Increase the drive to destabilize the numerical branch")
    omega = k[j] * wt.frequency(wt.model("K4", drive=drive / k[j]))
    estimate = omega.imag * 2 * np.pi / n
    roots = [
        branch(d, r, kinetic, p, k[j] * wt.marginal(0.5)[0], estimate, eig[:, j]) for p in (1, -1)
    ]
    return {
        "ns": n,
        "keff": float(k[j]),
        "undamped_gamma": float(omega.imag),
        "harmonic": abs(round(n * np.fft.fftfreq(n)[power.argmax()])),
        "roots": roots,
        "threshold": max(b["threshold"] for b in roots),
    }


def check_rk4(result, kinetic):
    """Evolve predicted field-coupled eigenvectors with the uncompressed JAX solver."""
    import jax

    from gyaradax.operators.fields import _compute_fields
    from verification import wave_run
    from verification.sbp_slab import evolve

    n = result["ns"]
    d, r = spatial(n)
    point = wt.model("K4", drive=kinetic.drive)
    grid = {"ns": n, "nvpar": len(kinetic.speed), "nmu": kinetic.mu, "vpmax": 4.0}
    g, p, pre = wave_run.setup(point, grid, "upwind", 0.0, 1)
    dt = 0.1 / n
    steps = 5 * n

    @jax.jit
    def advance(initial, eps):
        params = replace(p, disp_par=eps)

        final = evolve(initial, g, params, pre, dt, steps)
        return _compute_fields(final, g, params, pre)[0][:, 0, 0]

    rows = []
    for b in result["roots"]:
        parity = b["parity"]
        matrix, _ = response(d, r, b["threshold"], kinetic, parity)
        target = np.linalg.svd(matrix(-1j * b["omega"]))[2][-1].conj()
        for scale in (0.95, 1.0, 1.05):
            eps = b["threshold"] * scale
            lam, phi = pole(d, r, kinetic, parity, eps, b["omega"], target)
            v = kinetic.speed[:, None, None]
            stream = n / (2 * np.pi) * (v * d + eps * abs(v) * r)
            rhs = kinetic.inject[:, None] * phi
            modes = np.linalg.solve(lam * np.eye(n) + stream, rhs[..., None])[..., 0]
            norm = np.sqrt(sp.block_weights(ParallelClosure.SBP_4_2_LINKED, n))
            # The omitted mu complement has no charge at any later time.
            coeff = kinetic.lift @ modes / norm
            initial = pre.species.fmaxwl * pre.species.bessel * coeff[:, None, :, None, None]
            final = np.asarray(advance(initial, jnp.array(eps)))
            observed = np.log(np.vdot(phi, final * norm)) / (dt * steps)
            error = np.linalg.norm(final * norm - phi * np.exp(lam * dt * steps))
            if not error < 1e-6:
                raise ValueError(f"RK4 did not reproduce the predicted mode: {error=}")
            rows.append(
                {
                    "parity": parity,
                    "eps": eps,
                    "predicted": lam.real,
                    "measured": float(observed.real),
                    "error": float(error),
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ns", nargs="+", type=int, default=[12, 18, 24, 36, 48, 72])
    parser.add_argument("--nv", type=int, default=256)
    parser.add_argument("--mu", type=int, default=48)
    parser.add_argument("--drive", type=float, default=2.4)
    parser.add_argument("--rk4", action="store_true")
    args = parser.parse_args()
    kinetic = characteristics(args.nv, args.mu, args.drive)
    rows = []
    for n in args.ns:
        result = marginal(n, kinetic)
        if args.rk4:
            result["rk4"] = check_rk4(result, kinetic)
        print(result, flush=True)
        result["scalar"] = list(gain(n, STRENGTHS))
        rows.append(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(
            {"nv": args.nv, "mu": args.mu, "drive": args.drive, "rows": rows},
            indent=2,
            allow_nan=False,
        )
    )
