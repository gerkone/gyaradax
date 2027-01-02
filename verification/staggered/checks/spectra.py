"""Check reduced linear spectra with restarted Arnoldi."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from gyaradax.solver.filtered_probe import rk4_factor
from gyaradax.solver.krylov import arnoldi_factory, restart_basis

from .. import linear
from ..core.velocity import unfold


def diagnostics(op, state, order):
    """Measure the continuous-time eigenpair and work independently of RK4 sampling."""
    value, residuals = op.mode_estimate(state, 0)
    value = complex(value)
    dual = op.dual(state)

    def inner(pair):
        return float(sum(np.vdot(x, y).real for x, y in zip(dual, pair, strict=True)))

    norm = inner(state)
    stage = op.stage(state)
    parts, loss = stage.rates, stage.powers
    work = {key: inner(pair) / norm for key, pair in parts.items()}
    power = {key: float(v) / norm for key, v in loss.items()}
    fields = linear.profiles(op.fields(state), op.cells, order)
    even = {k: linear.even_fraction(x) for k, x in fields.items() if np.any(x)}
    phi = fields["phi"].reshape(len(order), -1)
    parallel = linear.spectrum(phi, 1)
    velocity = []
    for sign, x, w in zip((1, -1), state, op.weights, strict=True):
        signed = np.asarray(unfold(x, sign, op.nv)) * np.sqrt(w)
        velocity.append([linear.spectrum(y, 0) for y in signed.reshape(-1, *signed.shape[-5:])])
    velocity = np.sum(velocity, axis=0)

    def fractions(x):
        return np.divide(
            x,
            x.sum(axis=-1, keepdims=True),
            out=np.zeros_like(x),
            where=x.sum(axis=-1, keepdims=True) > 0,
        ).tolist()

    errors = [abs(sum(work.values()) - value.real), abs(work["drift"])]
    errors.extend(abs(work[key] + v) for key, v in power.items())
    return {
        "gamma": value.real,
        "phase_rate": value.imag,
        "residuals": {k: float(v) for k, v in residuals.items()},
        "even_fraction": even,
        "phi_spectrum": fractions(parallel),
        "velocity_spectrum": fractions(velocity),
        "work": work,
        "loss": power,
        "balance_error": max(errors),
    }, fields


def solve(op, order, args, dt):
    """Restart Arnoldi on the RK4 window and score Ritz vectors with the generator."""
    start = linear.noise(op, args.seed)
    vector, unpack = ravel_pytree(start)

    def advance(x):
        return ravel_pytree(op.advance(unpack(x), dt, args.steps))[0]

    m, k = args.ncv, args.modes
    if m >= vector.size:
        raise ValueError("Krylov dimension must be smaller than the state")
    basis = (
        jnp.zeros((m + 1, vector.size), dtype=vector.dtype)
        .at[0]
        .set(vector / jnp.linalg.norm(vector))
    )
    h = jnp.zeros((m + 1, m), dtype=vector.dtype)
    first, extend = (arnoldi_factory(advance, m, vector.dtype, start=i) for i in (0, k))
    for cycle in range(1, args.cycles + 1):
        basis, h = (first if cycle == 1 else extend)(basis, h)
        matrix = np.asarray(h)
        if not np.isfinite(matrix).all():
            raise FloatingPointError(f"Nonfinite RK4 window at ceiling {dt} with {args.steps} steps")
        theta, y = np.linalg.eig(matrix[:m])
        selected = np.argsort(-abs(theta))[:k]
        y = y[:, selected]
        theta = theta[selected]
        bounds = abs(matrix[m, -1] * y[-1])
        if cycle == args.cycles or np.all(bounds <= args.tol * abs(theta)):
            modes = []
            for mu, vec in zip(theta, y.T @ np.asarray(basis[:m]), strict=True):
                state = op.project(unpack(vec))
                row, fields = diagnostics(op, state, order)
                rate = complex(row["gamma"], row["phase_rate"])
                predicted = rk4_factor(dt * rate) ** args.steps
                row["window_error"] = float(abs(predicted - mu) / max(1.0, abs(mu)))
                errors = [*row["residuals"].values(), row["window_error"], row["balance_error"]]
                if not np.isfinite(errors).all():
                    raise FloatingPointError("Nonfinite residual, check the timestep and grid")
                row["resolved"] = bool(max(errors) <= args.tol)
                modes.append((row, fields))
            if cycle == args.cycles or all(row["resolved"] for row, _ in modes):
                break
        basis, h = restart_basis(basis, h, jnp.asarray(y))

    modes.sort(key=lambda pair: -pair[0]["gamma"])
    return modes, cycle


def configure(parser):
    linear.configure(parser, linear.CASES)
    parser.add_argument("--archive", type=Path, help="reference archive for 543 and 775")
    parser.add_argument("--modes", type=int, default=2)
    parser.add_argument("--ncv", type=int, default=24)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-6)


def execute(args, parser):
    if args.case in ("543", "775") and not args.archive:
        parser.error("543 and 775 require --archive")
    if not (0 < args.modes < args.ncv and args.cycles > 0 and 0 < args.tol < 1):
        parser.error("invalid Krylov dimensions or tolerance")
    op, order, report = linear.prepare(args, parser, adaptive=False)
    if args.dry_run:
        return 0
    modes, cycles = solve(op, order, args, report["timestep"]["ceiling"])
    report.update(cycles=cycles, modes=[row for row, _ in modes])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
    )
    np.savez(
        args.out / "fields.npz",
        **{f"{key}_{i}": x for i, (_, fields) in enumerate(modes) for key, x in fields.items()},
    )
    for row, _ in modes:
        print(row["gamma"], row["phase_rate"], row["residuals"], row["resolved"])
    return 0 if all(row["resolved"] for row, _ in modes) else 1
