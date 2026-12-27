"""Checkerboard verification on the JAX linear, nonlinear and RK4 paths."""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import i0e

from gyaradax.backends import create_ops
from gyaradax.core.config import ParallelClosure, SBPDamping
from gyaradax.core.jax_config import enable_x64
from gyaradax.core.params import NATIVE_DISP, SBP_DISP
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients
from verification import kinetic_checkerboard as kinetic
from verification import orbit_run, orbit_theory, wave_run, wave_theory
from verification.checkerboard_theory import Chain, Polarizations, carrier
from verification.sbp_slab import evolve, relink


def _fit(time, signal):
    """Fit exp(-i omega t + gamma t) over the K7 window and retain the misfit."""
    window = time >= 2
    t, y = time[window], signal[window]
    if not np.isfinite(y).all() or np.any(y == 0):
        raise FloatingPointError("Unresolved complex amplitude in K7 fit")
    phase = np.unwrap(np.angle(y))
    slope, offset = np.polyfit(t, np.log(abs(y)) + 1j * phase, 1)
    error = np.linalg.norm(np.exp(offset + slope * t) - y) / np.linalg.norm(y)
    return {"gamma": slope.real, "omega": -slope.imag, "residual": error}


def driven(ns, method, strength, *, closure="sbp_4_2_linked", step_factor=1, experiment=None):
    """CB1. Evolve separate physical and spurious launches to resolve transfer."""
    chain = Chain(ns, closure=closure)
    if experiment is None:
        if chain.spurious.shape[1] != 1:
            raise ValueError("CB1 requires exactly one nonconstant null mode")
        seed = chain.spurious[:, 0]
    else:
        chain = experiment.chain
        seed = carrier(chain)
    profiles = np.stack((np.ones(ns), seed))
    point = wave_theory.model("K7")
    w = wave_theory.frequency(point)
    grid = {"ns": ns, "nvpar": 32, "nmu": 32, "vpmax": 4.0}
    geom, p, pre = wave_run.setup(point, grid, method, strength, 1, closure)
    vp = np.asarray(geom["vpgr"])[:, None]
    y = 2 * np.asarray(geom["mugr"])[None, :]
    fm = np.exp(-(vp**2) - y) / np.pi**1.5
    velocity = fm * wave_theory.distribution(point, w, vp, y)[0]
    initial = jnp.asarray((velocity[..., None] * profiles[:, None, None, :])[..., None, None])
    ops = create_ops(pre, p)
    if not isinstance(step_factor, int) or step_factor < 1:
        raise ValueError("Expected a positive timestep subdivision factor")
    substeps = step_factor * ((ns + 31) // 32)
    dt = 1 / (32 * substeps)

    def potential(u):
        return ops.compute_fields(u, geom, p)[0][:, 0, 0]

    def step(u):
        return evolve(u, geom, p, pre, dt, substeps)

    if experiment is not None:
        potential, step = experiment.driven(geom, p, dt, substeps)

    def advance(u, _):
        return step(u), potential(u)

    def trace(u):
        final, values = jax.lax.scan(advance, u, None, length=256)
        last = potential(final)
        return final[..., 0, 0], jnp.vstack((values, last))

    final, phi = map(np.asarray, jax.vmap(trace)(initial))
    if not np.isfinite(final).all() or not np.isfinite(phi).all():
        raise FloatingPointError("Nonfinite K7 evolution")
    time = np.linspace(0, 8, 257)
    amp = phi @ (profiles * chain.norm).T
    smooth, gridscale = amp[0, :, 0], amp[1, :, 1]
    weight = np.asarray(geom["intvp"])[:, None] * np.asarray(geom["intmu"]) / fm
    polar = 1 + point.adiabatic - i0e(point.k**2 / 2)
    energy = np.vstack(
        ((np.sqrt(weight)[..., None] * final[1]).reshape(-1, ns), np.sqrt(polar) * phi[1, -1])
    )
    physical = _fit(time, smooth)
    growth = np.log(abs(gridscale[-1] / gridscale[0])) / time[-1]
    initial_power = np.sum(weight * abs(velocity) ** 2) + polar * abs(gridscale[0]) ** 2
    final_power = np.sum(abs(energy) ** 2 * chain.norm)
    return {
        "case": "CB1",
        "grid": grid,
        "dt": dt,
        "gamma_ref": w.imag,
        "omega_ref": w.real,
        "physical": physical,
        "checker": _fit(time, gridscale),
        "net_gamma": growth,
        "phi_gain": abs(gridscale[-1] / gridscale[0]),
        "energy_gain": final_power / initial_power,
        "off_null_gain": np.sum(
            abs(energy - (energy @ (chain.norm * profiles[1]))[:, None] * profiles[1]) ** 2
            * chain.norm
        )
        / initial_power,
        "trace_error": np.max(abs(gridscale - smooth) / abs(smooth)),
        "transfer_to_constant": np.max(abs(amp[1, :, 0])) / abs(gridscale[0]),
        "transfer_from_constant": np.max(abs(amp[0, :, 1] / smooth)),
        "phi": chain.diagnostics(phi[1, -1]),
        "g": chain.diagnostics(energy),
        "seed": chain.diagnostics(profiles[1]),
    }


def _probe(chain, waves, method, strength):
    """Probe all input cells and characteristics, including the field solve.

    Returns:
        Central and damped generators in characteristic coordinates, and the
        largest errors of the field solve, velocity span and Fourier support.
    """
    ns = chain.ns
    if chain.blocks != 2 and not (chain.closed and chain.blocks == 1):
        raise ValueError("Expected a periodic block or a linked P4 pair")

    def configure(d):
        return orbit_run.setup(
            orbit_run.configuration("P4", ns=ns, closure=chain.closure, damping=method, strength=d)
        )

    geom, p, ix = configure(strength)
    undamped = configure(0.0)[1]
    ix = ix[: chain.blocks]
    if chain.closed:
        targets = [2, 0] if chain.blocks == 2 else [0, 2]
        links = np.array([geom["ixplus"], geom["ixminus"]])
        links[:, [0, 2], 1] = targets
        relink(geom, *links)
    pre = stage_coefficients(geom, p)
    ops = create_ops(pre, p)
    free = create_ops(stage_coefficients(geom, undamped), undamped)
    basis = jnp.asarray(waves.g.reshape(2, 2, 4, 4))

    def probe(index):
        mode, cell = index // chain.size, index % chain.size
        state = jnp.zeros((2, 2, 4, ns, 3, 2), dtype=jnp.complex128)
        u = state.at[..., cell % ns, jnp.asarray(ix)[cell // ns], 1].set(basis[..., mode])
        phi, apar, _ = ops.compute_fields(u, geom, p)
        f = g_to_f(u, apar, p, pre)

        def unfold(a):
            return a[..., 1][..., ix].swapaxes(-2, -1).reshape(-1, chain.size)

        def outside(a):
            return jnp.max(abs(a.at[..., jnp.asarray(ix), 1].set(0)))

        central = free.linear_rhs(f, phi, undamped, apar=apar)
        out = phi, apar, central, ops.linear_rhs(f, phi, p, apar=apar)
        return jnp.vstack([unfold(a) for a in out]), jnp.stack([outside(a) for a in out])

    batch = jax.jit(jax.vmap(probe))
    groups = np.arange(4 * chain.size).reshape(-1, 4 * np.gcd(ns, 16))
    data, leakage = (np.concatenate(x) for x in zip(*(jax.device_get(batch(g)) for g in groups)))
    if not np.isfinite(data).all() or not np.isfinite(leakage).all():
        raise FloatingPointError("Nonfinite slab response")
    fields, central, total = np.split(data.real, [2, 18], axis=1)
    fields = fields.reshape(4, chain.size, 2, -1)
    expected = waves.fields.T[:, None, :, None] * np.eye(chain.size)[None, :, None, :]
    coeffs = [waves.project @ rate for rate in (central, total)]
    errors = {
        "imaginary": np.max(abs(data.imag)),
        "field": np.max(abs(fields - expected) / (1 + abs(expected))),
        "span": max(
            np.max(abs(waves.g @ coeff - rate) / (ns + abs(rate)))
            for coeff, rate in zip(coeffs, (central, total))
        ),
        "leakage": np.max(leakage),
    }
    return *(coeff.reshape(4 * chain.size, -1).T for coeff in coeffs), errors


def _path(generator, mode, seed, duration, count):
    """Propagate the measured semidiscrete operator without an RK error."""
    size = len(seed)
    initial = np.zeros((4, size), dtype=seed.dtype)
    initial[mode] = seed
    values = expm_multiply(generator, initial.ravel(), start=0, stop=duration, num=count + 1)
    return values.reshape(count + 1, 4, size)


def _spectrum(chain, waves, central, total, form, strength):
    """CB3. Record the complex Rayleigh quotient and non-Fourier remainder."""
    n = chain.size
    k = np.arange(n // 2 + 1)
    theta = 2 * np.pi * k / n
    modes = np.exp(1j * theta[:, None] * np.arange(n))
    order, matrix = form.order, form.wave_power(waves)
    rows = []
    for i, c in enumerate(waves.c):
        sl = slice(i * n, (i + 1) * n)
        expected = strength * matrix[i, i] * chain.ns * (2 * np.sin(theta / 2)) ** (2 * order)
        response = modes @ total[sl, sl].T
        rate = np.sum(modes.conj() * response * chain.norm, axis=1)
        interior = modes @ central[sl, sl][n // 2] / modes[:, n // 2]
        fd4 = 4 / 3 * np.sin(theta) - np.sin(2 * theta) / 6
        remainder = np.sqrt(abs(response - rate[:, None] * modes) ** 2 @ chain.norm)
        rows.append(
            {
                "c": c,
                "omega": -rate.imag,
                "decay": -rate.real,
                "expected": expected,
                "symbol_error": np.max(abs(interior / (-1j * c * chain.ns) - fd4)),
                # one is the allowed relative error plus the roundoff of the central part
                "decay_error": np.max(
                    abs(-rate.real - expected) / (1e-10 * expected + 1e-14 * abs(c) * chain.ns)
                ),
                "leakage": remainder,
            }
        )
    return {"case": "CB3", "theta": theta, "branches": rows}


def _periodic(chain, waves, generator):
    """CB2 and CB4. Monitor each characteristic and both nonzero fields."""
    n = chain.size
    if chain.spurious.shape[1] != int(n % 2 == 0):
        raise AssertionError("Unexpected periodic nullity")
    harmonic = np.exp(2j * np.pi * np.arange(n) / n)
    seed = carrier(chain)
    rows = []
    for i, c in enumerate(waves.c):
        if chain.blocks == 1:
            t = 10 / (chain.ns * abs(c))
            path = _path(generator, i, seed, t, 40)
            energy = abs(path) ** 2 @ chain.norm
            fields = waves.fields @ path
            ratios = np.sqrt(abs(fields) ** 2 @ chain.norm)
            ratios /= ratios[0].copy()
            rows.append(
                {
                    "case": "CB2",
                    "c": c,
                    "duration": t,
                    "energy": energy[-1].sum() / energy[0].sum(),
                    "other_peak": np.delete(energy, i, axis=1).sum(axis=1).max() / energy[0].sum(),
                    "phi": ratios[-1, 0],
                    "apar": ratios[-1, 1],
                    "phi_peak": ratios[:, 0].max(),
                    "apar_peak": ratios[:, 1].max(),
                    "seed": chain.diagnostics(seed),
                    "g": chain.diagnostics(path[-1]),
                    "phi_content": chain.diagnostics(fields[-1, 0]),
                    "apar_content": chain.diagnostics(fields[-1, 1]),
                }
            )
        path = _path(generator, i, harmonic, chain.blocks / abs(c), 16)
        phase = np.exp(-2j * np.pi * np.sign(c) * np.arange(17) / 16)
        error = path.copy()
        error[:, i] -= phase[:, None] * harmonic
        norm = np.sqrt(np.sum(abs(error) ** 2 @ chain.norm, axis=1) / chain.blocks)
        fields = waves.fields @ path[-1]
        rows.append(
            {
                "case": "CB4",
                "c": c,
                "blocks": chain.blocks,
                "transit_error": norm[-1],
                "max_error": norm.max(),
                "seed": chain.diagnostics(harmonic),
                "g": chain.diagnostics(path[-1]),
                "phi": chain.diagnostics(fields[0]),
                "apar": chain.diagnostics(fields[1]),
            }
        )
    return rows


def _work(form, flat, dt):
    rate = np.sum(flat.conj() * (form @ flat.T).T, axis=1).real
    return simpson(rate, dx=dt)


def _packets(chain, waves, generator, volume, faces):
    """CB5. Account for volume and boundary work on the two-block P4 chain."""
    x = (np.arange(chain.size) + 0.5) / chain.ns - 0.5
    packet = orbit_theory.packet(x)
    rows = []
    for i in (0, 2):
        c = waves.c[i]
        for seeded in (False, True):
            seed = packet * (-1.0) ** np.arange(chain.size) if seeded else packet
            duration = chain.blocks / c
            count = 16 * chain.size
            path = _path(generator, i, seed, duration, count)
            power = np.sum(abs(path) ** 2 @ chain.norm, axis=1)
            flat = path.reshape(count + 1, -1)

            loss = _work(2 * volume, flat, duration / count) / power[0]
            boundary = _work(faces, flat, duration / count) / power[0]
            remaining = power[-1] / power[0]
            exact = orbit_theory.packet_energy(
                chain.blocks, np.linspace(0, chain.blocks, count + 1)
            )
            rows.append(
                {
                    "case": "CB5",
                    "c": c,
                    "seeded": seeded,
                    "volume": loss,
                    "faces": boundary,
                    "remaining": remaining,
                    "defect": 1 - loss - boundary - remaining,
                    "energy_error": np.max(abs(power / power[0] - exact)),
                    "initial": chain.diagnostics(seed),
                    "midpoint": chain.diagnostics(path[count // 2]),
                }
            )
    return rows


def slab_cases(chain, method, strength, waves=None):
    """Compare the full reduced operator with theory before measuring trajectories."""
    waves = Polarizations() if waves is None else waves
    central, total, probe = _probe(chain, waves, method, strength)
    form = chain.form(method)
    ref, volume, faces = waves.matrices(chain, form)
    weight = np.tile(chain.norm, 4)[:, None]
    stage = weight * total
    errors = {
        "central": np.max(abs(weight * central - ref)),
        "damping": np.max(abs(weight * (central - total) - strength * volume)),
        "balance": np.max(abs(stage + stage.T + faces + strength * (volume + volume.T))),
    }
    mixing = strength * form.wave_power(waves)
    decoupled = not np.any(mixing - np.diag(np.diag(mixing)))
    rows = [
        dict(
            case="operator",
            blocks=chain.blocks,
            closed=chain.closed,
            decoupled=decoupled,
            **probe,
            **errors,
        )
    ]
    generator = csr_matrix(total)
    if chain.closed:
        if chain.blocks == 1:
            rows.append(_spectrum(chain, waves, central, total, form, strength))
        rows.extend(_periodic(chain, waves, generator))
    else:
        rows.extend(
            _packets(chain, waves, generator, csr_matrix(strength * volume), csr_matrix(faces))
        )
    return rows


CASES = tuple(f"CB{i}" for i in range(1, 10))


def inapplicable(ns, closure):
    """Return the cases without a reference on this grid and closure, with the reason."""
    reasons = {}
    if ns % 2:
        reasons["CB1"] = "no extra null mode on odd grids"
    if closure == "native":
        reasons["CB5"] = "no open-end reference for the native closure"
    return reasons


def suite(
    ns,
    method,
    strength,
    waves=None,
    *,
    closure="sbp_4_2_linked",
    cases=CASES,
    me=0.04,
    nvpar=32,
    nmu=64,
    kperp=0.1,
    shear=1.0,
):
    """Run one resolution with separate mathematical and suppression checks.

    The native closure has no damping variants and no reference for open ends.
    """
    if closure == "native" and method != "curvature":
        raise ValueError("The native closure has no damping variants. Leave the default")
    if not jax.config.x64_enabled:
        raise ValueError("Checkerboard verification requires FP64")
    if ns < 10 or strength < 0 or not np.isfinite(strength):
        raise ValueError("Expected ns >= 10 and a finite nonnegative strength")
    if not cases or not set(cases) <= set(CASES):
        raise ValueError("Expected a nonempty selection from CB1 through CB9")
    if min(me, kperp) <= 0 or not np.isfinite([me, kperp, shear]).all():
        raise ValueError("Expected positive mass and wavenumber and finite shear")
    skipped = {k: v for k, v in inapplicable(ns, closure).items() if k in cases}
    rows = []

    def attempt(source, run, *args):
        try:
            result = run(*args)
            for row in result:
                if not all(
                    np.isfinite(v).all() for v in jax.tree.leaves(row) if not isinstance(v, str)
                ):
                    raise FloatingPointError(f"Nonfinite {row['case']} result")
            rows.extend(result)
        except FloatingPointError as error:
            rows.append({"case": "unresolved", "source": source, "reason": str(error)})

    if "CB1" in cases and "CB1" not in skipped:
        attempt("driven", lambda: [driven(ns, method, strength, closure=closure)])
    shapes = [(1, True)] if set(cases).intersection(("CB2", "CB3", "CB4")) else []
    if "CB4" in cases:
        shapes.append((2, True))
    if "CB5" in cases and "CB5" not in skipped:
        shapes.append((2, False))
    for chain in (Chain(ns, *shape, closure) for shape in shapes):
        attempt(_label(chain.blocks, chain.closed), slab_cases, chain, method, strength, waves)
    rows = [r for r in rows if r["case"] in (*cases, "operator", "unresolved")]
    slab = Chain(ns, closure=closure)
    if "CB6" in cases:
        attempt("CB6", lambda: [kinetic.separation(slab, method, strength, kperp, me)])
    if "CB7" in cases:
        attempt("CB7", kinetic.dispersion, slab, method, strength, me, nvpar, nmu)
    if "CB8" in cases:
        attempt("CB8", kinetic.transfer, slab, method, strength)
    if "CB9" in cases:
        attempt("CB9", kinetic.connection, slab, method, strength, kperp, me, shear)
    return {
        "ns": ns,
        "cases": list(cases),
        "skipped": skipped,
        "kinetic": {"me": me, "kperp": kperp, "shear": shear},
        "parallel_closure": closure,
        "damping": None if closure == "native" else method,
        "strength": strength,
        "precision": "fp64",
        "sbp_origin": "frozen",
        "backend": "jax",
        "device": jax.devices()[0].device_kind,
        "checks": assess(rows, strength),
        "rows": rows,
    }


def _label(blocks, closed):
    return f"{blocks} blocks " + ("closed" if closed else "open")


def assess(rows, strength):
    """Separate the driven suppression criterion from the discrete identities."""
    checks = {}
    volume = {(r["c"], r["seeded"]): r["volume"] for r in rows if r["case"] == "CB5"}
    for row in rows:
        case = row["case"]
        if case == "operator":
            decoupled = row["decoupled"]
            label = _label(row["blocks"], row["closed"])
            checks[label] = max(row["central"], row["damping"]) < 1e-10 and row["balance"] < 1e-11
            checks["probe " + label] = (
                row["imaginary"] < 1e-12 and max(row["field"], row["span"]) < 2e-12
            )
            checks["support " + label] = row["leakage"] < 1e-12
        if case == "unresolved":
            checks["resolved " + row["source"]] = False
        if case in ("CB6", "CB7", "CB8", "CB9"):
            label = str(row.get("mode", row.get("parents", row.get("q", ""))))
            for key, error in row["errors"].items():
                checks[f"{case} {key} {label}".strip()] = error < 1e-10
            if "energy_growth" in row:
                checks[f"{case} energy {label}".strip()] = row["energy_growth"] < 1e-10
        if case == "CB7":
            if label in ("edge", "null", "resolved"):
                checks[f"CB7 carrier {label}"] = (
                    row["high"] < 0.5 if label == "resolved" else row["high"] > 0.5
                )
            for comparison, reference in (
                ("spatial", row["physical"]),
                ("continuum_velocity", row["continuum_effective"]),
                ("continuum_combined", row["continuum_physical"]),
            ):
                if "unresolved" in reference:
                    checks[f"CB7 {comparison} resolved {label}"] = False
                    continue
                if reference.get("count") == 0:
                    checks[f"CB7 {comparison} below floor {label}"] = (
                        row["gamma"] < reference["floor"]
                    )
                    continue
                if reference.get("count", 1) > 1:
                    checks[f"CB7 {comparison} isolated {label}"] = False
                    continue
                for key in ("gamma", "omega", "electron_charge"):
                    actual, target = row[key], reference[key]
                    if key == "electron_charge":
                        actual, target = complex(*actual), complex(*target)
                    name = f"CB7 {comparison} {key} {label}"
                    checks[name] = abs(actual - target) < 0.01 * abs(target)
        if case == "CB3":
            for branch in row["branches"]:
                checks[f"symbol {branch['c']}"] = branch["symbol_error"] < 1e-11
                checks[f"projected damping {branch['c']}"] = branch["decay_error"] < 1
        if case == "CB1":
            for key in ("gamma", "omega"):
                checks[key] = abs(row["physical"][key] / row[key + "_ref"] - 1) < 0.01
            checks["constant isolation"] = (
                max(row["transfer_from_constant"], row["transfer_to_constant"]) < 1e-10
            )
            if strength == 0:
                checks["undamped identity"] = row["trace_error"] < 1e-10
            else:
                checks["absolute suppression"] = row["net_gamma"] < 0 and row["energy_gain"] < 1
        if case == "CB2":
            checks[f"energy {row['c']}"] = (
                row["energy"] < 1 if strength else abs(row["energy"] - 1) < 1e-11
            )
            if decoupled:
                checks[f"polarization {row['c']}"] = row["other_peak"] < 1e-20
        if case == "CB5":
            checks[f"budget {row['c']} seeded={row['seeded']}"] = abs(row["defect"]) < 1e-6
            if row["seeded"] and strength > 0:
                checks[f"selective damping {row['c']}"] = (
                    row["volume"] > volume[row["c"], False] > 0
                )
    return checks


def refinement(coarse, fine):
    """Compare smooth transits, packets and kinetic parallel wavenumbers on like grids."""
    a, b = coarse["ns"], fine["ns"]
    settings = (coarse.keys() | fine.keys()) - {"ns", "rows", "checks", "refinement"}
    if (
        a >= b
        or a % 2 != b % 2
        or any(not np.array_equal(coarse.get(k), fine.get(k)) for k in settings)
    ):
        raise ValueError("Expected increasing grids of like parity and matching settings")
    if [r["case"] for r in coarse["rows"]] != [r["case"] for r in fine["rows"]]:
        return {"comparable cases": False}
    # decoupled branches give both fields the profile of g
    decoupled = any(r["case"] == "operator" and r["decoupled"] for r in coarse["rows"])
    checks = {}
    for first, last in zip(coarse["rows"], fine["rows"], strict=True):
        if first["case"] == "CB7" and first["mode"] == "resolved":
            target = 0.1 * np.sqrt(coarse["kinetic"]["me"])
            checks["CB7 resolved wavenumber"] = abs(last["kpar_effective"] / target - 1) < max(
                abs(first["kpar_effective"] / target - 1), 1e-12
            )
        if first["case"] == "CB4":
            label = f"{first['blocks']} blocks c={first['c']}"
            checks["transit " + label] = last["transit_error"] < max(first["transit_error"], 1e-12)
            for field in ("g",) if decoupled else ("g", "phi", "apar"):
                # a translation-invariant operator leaves only roundoff in the upper band
                checks[field + " high " + label] = last[field]["high"] < max(
                    first[field]["high"], 1e-24
                )
        if first["case"] == "CB5" and not first["seeded"]:
            checks[f"packet c={first['c']}"] = last["energy_error"] < first["energy_error"]
    return checks


def main():
    """Report every grid and return one if any check fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", type=int, nargs="+", default=[16, 17, 32, 33])
    parser.add_argument(
        "--closure", choices=[*ParallelClosure], default=ParallelClosure.SBP_4_2_LINKED
    )
    parser.add_argument("--damping", choices=[*SBPDamping], default=SBPDamping.CURVATURE)
    parser.add_argument("--strength", type=float, help="Production default of the closure if unset")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument(
        "--me", type=float, default=0.04, help="Electron to ion mass ratio in CB6, CB7 and CB9"
    )
    parser.add_argument(
        "--kperp", type=float, default=0.1, help="CB6 wavenumber and CB9 central wavenumber"
    )
    kinetic.velocity_options(parser)
    parser.add_argument("--shear", type=float, default=1.0, help="CB9 metric shear")
    args = parser.parse_args()
    if args.strength is None:
        args.strength = NATIVE_DISP if args.closure == "native" else SBP_DISP
    if all(set(args.cases) <= inapplicable(ns, args.closure).keys() for ns in args.ns):
        parser.error("No requested case applies to this closure on any grid")
    enable_x64()
    previous, passed = {}, True
    for ns in args.ns:
        result = suite(
            ns,
            args.damping,
            args.strength,
            closure=args.closure,
            cases=args.cases,
            me=args.me,
            nvpar=args.nvpar,
            nmu=args.nmu,
            kperp=args.kperp,
            shear=args.shear,
        )
        if ns % 2 in previous:
            coarse = previous[ns % 2]
            result["refinement"] = {"from_ns": coarse["ns"], "checks": refinement(coarse, result)}
            passed &= all(result["refinement"]["checks"].values())
        passed &= all(result["checks"].values())
        previous[ns % 2] = result
        print(json.dumps(result, default=lambda x: x.tolist(), allow_nan=False), flush=True)
        jax.clear_caches()
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
