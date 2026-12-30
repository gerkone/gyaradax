"""Follow a STEP mode in time on a single open chain."""

import json
import signal
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np

from workflows.comparisons.step import mode_window

from . import linear


def configure(parser):
    linear.configure(parser, ("mtm", "hybrid"))
    parser.add_argument("--windows", type=int, required=True, help="maximum number of RK4 windows")
    parser.add_argument("--max-seconds", type=float, help="wall limit from the start of evolution")
    parser.add_argument("--tol", type=float, default=5e-4, help="rate and channel residual limit")
    parser.add_argument("--mode-windows", type=int, default=5, help="consecutive passing windows")
    parser.add_argument(
        "--max-gain",
        type=float,
        default=10.0,
        help="reject a window at or above this amplification",
    )
    parser.add_argument("--checkpoint-seconds", type=float, default=300.0)


def checkpoint(directory, state, order, dt, count, fields, name):
    """Replace a complete normalized state only after the new file is closed."""
    temp = directory / "next.npz"
    np.savez(temp, even=state[0], odd=state[1], order=order, dt=dt, step=count, **fields)
    temp.replace(directory / name)


def evolve(op, order, args, divisor, stopped):
    """Renormalize after every RK4 window and compare field growth with the generator."""
    advance = jax.jit(lambda u: op.advance(u, args.dt, args.steps)[0])
    estimate = jax.jit(lambda u: op.mode_estimate(u, 0))
    fields = jax.jit(op.fields)

    @jax.jit
    def norm(u):
        return jnp.sqrt(sum(jnp.vdot(a, b).real for a, b in zip(u, op.dual(u), strict=True)))

    state = linear.noise(op, args.seed)
    initial = float(norm(state))
    if not 0 < initial < np.inf:
        raise FloatingPointError("Invalid initial energy")
    state = tuple(x / initial for x in state)
    previous = linear.profiles(fields(state), op.cells, order)["phi"]
    interval = args.dt * args.steps * divisor
    streak = 0
    elapsed = 0.0
    start = saved = monotonic()
    for i in range(1, args.windows + 1):
        jax.block_until_ready(state)
        before = monotonic()
        advanced = jax.block_until_ready(advance(state))
        seconds = monotonic() - before
        gain = float(norm(advanced))
        count = i * args.steps
        if not 0 < gain < args.max_gain:
            checkpoint(args.out, state, order, args.dt, count - args.steps, {}, "failed.npz")
            raise FloatingPointError(f"Invalid window amplification {gain}")
        state = tuple(x / gain for x in advanced)
        profiles = linear.profiles(fields(state), op.cells, order)
        phi = profiles["phi"]
        even = [linear.even_fraction(profiles[k]) for k in ("phi", "apar")]
        growth = np.log(gain * np.linalg.norm(phi) / np.linalg.norm(previous))
        observed = complex(growth, np.angle(np.vdot(previous, phi))) / interval
        previous = phi
        rate, errors = estimate(state)
        rate = complex(rate) / divisor
        errors = {k: float(v) for k, v in errors.items()}
        power = linear.spectrum(phi.reshape(len(order), op.n), 1)
        edge = power[-1] / power.sum()
        if (
            not np.isfinite([observed, rate, *errors.values(), *even, edge]).all()
            or errors["energy"] > 1 + 1e-6
        ):
            checkpoint(args.out, state, order, args.dt, count, profiles, "failed.npz")
            raise FloatingPointError(f"Invalid mode diagnostics at step {count}")
        parity, streak = mode_window(
            args.case, even, observed, rate, errors.values(), args.tol, streak
        )
        row = {
            "step": count,
            "t": i * interval,
            "gain": gain,
            "gamma": rate.real,
            "phase_rate": rate.imag,
            "observed_gamma": observed.real,
            "observed_phase_rate": observed.imag,
            "phi_even": even[0],
            "apar_even": even[1],
            "edge_fraction": edge,
            "residuals": errors,
            "parity": bool(parity),
            "streak": streak,
        }
        now = monotonic()
        if i == 1:
            warm = now
            row.update(warmup_seconds=seconds)
        else:
            elapsed += seconds
            steps = (i - 1) * args.steps
            row.update(
                steps_s=args.steps / seconds, rk4_avg=steps / elapsed, wall_avg=steps / (now - warm)
            )
        reason = None
        if streak >= args.mode_windows:
            reason = "converged"
        elif stopped():
            reason = "interrupted"
        elif args.max_seconds is not None and now - start >= args.max_seconds:
            reason = "wall limit"
        elif i == args.windows:
            reason = "window limit"
        if i == 1 or reason or now - saved >= args.checkpoint_seconds:
            checkpoint(args.out, state, order, args.dt, count, profiles, "checkpoint.npz")
            saved = now
        print(json.dumps(row, allow_nan=False), flush=True)
        if reason:
            return dict(row, stop=reason, converged=reason == "converged")


def execute(args, parser):
    if (
        min(args.windows, args.mode_windows) < 1
        or not 0 < args.tol < 1
        or not 1 < args.max_gain < np.inf
    ):
        parser.error("need positive window counts, 0 < tol < 1 and finite max-gain > 1")
    if not all(
        0 < x < np.inf for x in (args.max_seconds, args.checkpoint_seconds) if x is not None
    ):
        parser.error("time limits must be positive and finite")
    if not args.dry_run and args.out.exists():
        parser.error("run output directory already exists")
    op, order, report = linear.prepare(args, parser)
    if args.dry_run:
        return 0
    args.out.mkdir(parents=True)
    path = args.out / "report.json"
    path.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    interrupted = False

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        report["result"] = evolve(
            op, order, args, report["comparison"]["rate_divisor"], lambda: interrupted
        )
    finally:
        signal.signal(signal.SIGTERM, previous)
    path.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    return int(not report["result"]["converged"])
