"""Checkerboard verification on the production JAX stage and K7 RK4 path."""

import argparse
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import i0e

from gyaradax.backends import create_ops
from gyaradax.core.jax_config import enable_x64
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients
from verification import orbit_run, orbit_theory, wave_run, wave_theory
from verification.checkerboard_theory import Chain, Polarizations
from verification.sbp_slab import evolve


def _fit(time, signal):
    """Fit exp(-i omega t + gamma t) over the K7 window and retain the misfit."""
    window = time >= 2
    t, y = time[window], signal[window]
    if not np.isfinite(y).all() or np.any(y == 0):
        raise ValueError("Unresolved complex amplitude in K7 fit")
    phase = np.unwrap(np.angle(y))
    slope, offset = np.polyfit(t, np.log(abs(y)) + 1j * phase, 1)
    error = np.linalg.norm(np.exp(offset + slope * t) - y) / np.linalg.norm(y)
    return {"gamma": slope.real, "omega": -slope.imag, "residual": error}


def driven(ns, method, strength, *, step_factor=1):
    """CB1. Evolve separate physical and spurious launches to resolve transfer."""
    chain = Chain(ns)
    if chain.spurious.shape[1] != 1:
        raise ValueError("CB1 requires exactly one nonconstant null mode")
    profiles = np.stack((np.ones(ns), chain.spurious[:, 0]))
    point = wave_theory.model("K7")
    w = wave_theory.frequency(point)
    grid = {"ns": ns, "nvpar": 32, "nmu": 32, "vpmax": 4.0}
    geom, p, pre = wave_run.setup(point, grid, method, strength, 1)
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

    def advance(u, _):
        phi = ops.compute_fields(u, geom, p)[0][:, 0, 0]
        return evolve(u, geom, p, pre, dt, substeps), phi

    def trace(u):
        final, values = jax.lax.scan(advance, u, None, length=256)
        last = ops.compute_fields(final, geom, p)[0][:, 0, 0]
        return final[..., 0, 0], jnp.vstack((values, last))

    final, phi = map(np.asarray, jax.vmap(trace)(initial))
    if not np.isfinite(final).all() or not np.isfinite(phi).all():
        raise ValueError("Nonfinite K7 evolution")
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
    """Probe all input cells and characteristics, including the field solve."""
    ns = chain.ns
    if chain.blocks != 2 and not (chain.closed and chain.blocks == 1):
        raise ValueError("Expected a periodic block or a linked P4 pair")
    m = orbit_run.configuration("P4", ns=ns, damping=method, strength=strength)
    geom, p, ix = orbit_run.setup(m)
    ix = ix[: chain.blocks]
    if chain.closed:
        targets = [2, 0] if chain.blocks == 2 else [0, 2]
        for key in ("ixplus", "ixminus"):
            geom[key] = geom[key].at[0, 1].set(targets[0]).at[2, 1].set(targets[1])
    pre = stage_coefficients(geom, p)
    np.testing.assert_allclose(pre.sbp.norm.ravel(), chain.norm[:ns], rtol=1e-13)
    ops = create_ops(pre, p)
    basis = jnp.asarray(waves.g.reshape(2, 2, 4, 4))

    def probe(index):
        mode, cell = index // chain.size, index % chain.size
        state = jnp.zeros((2, 2, 4, ns, 3, 2), dtype=jnp.complex128)
        u = state.at[..., cell % ns, jnp.asarray(ix)[cell // ns], 1].set(basis[..., mode])
        phi, apar, _ = ops.compute_fields(u, geom, p)
        f = g_to_f(u, apar, p, pre)

        def unfold(a):
            return a[..., 1][..., ix].swapaxes(-2, -1).reshape(-1, chain.size)

        def rhs(d):
            return unfold(ops.linear_rhs(f, phi, replace(p, sbp_disp=d), apar=apar))

        return jnp.vstack((unfold(phi), unfold(apar), rhs(0.0), rhs(strength)))

    batch = jax.jit(jax.vmap(probe))
    data = np.concatenate(
        [
            np.asarray(batch(group))
            for group in np.arange(4 * chain.size).reshape(-1, 4 * np.gcd(ns, 16))
        ]
    )
    np.testing.assert_allclose(data.imag, 0, atol=1e-12)
    fields, central, total = np.split(data.real, [2, 18], axis=1)
    np.testing.assert_allclose(
        fields.reshape(4, chain.size, 2, -1),
        waves.fields.T[:, None, :, None] * np.eye(chain.size)[None, :, None, :],
        atol=2e-12,
        rtol=2e-12,
    )

    def project(rate):
        coeff = waves.project @ rate
        np.testing.assert_allclose(waves.g @ coeff, rate, atol=2e-12 * ns, rtol=2e-12)
        return coeff.reshape(len(rate), -1).T

    return project(central), project(total)


def _path(generator, mode, seed, duration, count):
    """Propagate the measured semidiscrete operator without an RK error."""
    size = len(seed)
    initial = np.zeros((4, size), dtype=seed.dtype)
    initial[mode] = seed
    values = expm_multiply(generator, initial.ravel(), start=0, stop=duration, num=count + 1)
    return values.reshape(count + 1, 4, size)


def _spectrum(chain, waves, central, total, method, strength):
    """CB3. Record the complex Rayleigh quotient and non-Fourier remainder."""
    n = chain.size
    k = np.arange(n // 2 + 1)
    theta = 2 * np.pi * k / n
    modes = np.exp(1j * theta[:, None] * np.arange(n))
    order, matrix = waves.dissipation(method)
    rows = []
    for i, c in enumerate(waves.c):
        sl = slice(i * n, (i + 1) * n)
        expected = strength * matrix[i, i] * chain.ns * (2 * np.sin(theta / 2)) ** (2 * order)
        response = modes @ total[sl, sl].T
        rate = np.sum(modes.conj() * response * chain.norm, axis=1)
        interior = modes @ central[sl, sl][n // 2] / modes[:, n // 2]
        fd4 = 4 / 3 * np.sin(theta) - np.sin(2 * theta) / 6
        np.testing.assert_allclose(interior / (-1j * c * chain.ns), fd4, rtol=0, atol=1e-11)
        np.testing.assert_allclose(-rate.real, expected, rtol=1e-10, atol=1e-11 * abs(c) * chain.ns)
        remainder = np.sqrt(abs(response - rate[:, None] * modes) ** 2 @ chain.norm)
        rows.append(
            {
                "c": c,
                "omega": -rate.imag,
                "decay": -rate.real,
                "expected": expected,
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
    seed = chain.spurious[:, 0] if n % 2 == 0 else harmonic ** (n // 2)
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
            count = 8 * chain.size
            path = _path(generator, i, seed, duration, count)
            power = np.sum(abs(path) ** 2 @ chain.norm, axis=1)
            flat = path.reshape(count + 1, -1)

            loss = _work(2 * volume, flat, duration / count) / power[0]
            boundary = _work(faces, flat, duration / count) / power[0]
            remaining = power[-1] / power[0]
            rows.append(
                {
                    "case": "CB5",
                    "c": c,
                    "seeded": seeded,
                    "volume": loss,
                    "faces": boundary,
                    "remaining": remaining,
                    "defect": 1 - loss - boundary - remaining,
                    "initial": chain.diagnostics(seed),
                    "midpoint": chain.diagnostics(path[count // 2]),
                }
            )
    return rows


def slab_cases(chain, method, strength):
    """Compare the full reduced operator with theory before measuring trajectories."""
    waves = Polarizations()
    central, total = _probe(chain, waves, method, strength)
    ref, volume, faces = waves.matrices(chain, method)
    weight = np.tile(chain.norm, 4)[:, None]
    stage = weight * total
    errors = {
        "central": np.max(abs(weight * central - ref)),
        "damping": np.max(abs(weight * (central - total) - strength * volume)),
        "balance": np.max(abs(stage + stage.T + faces + 2 * strength * volume)),
    }
    rows = [dict(case="operator", blocks=chain.blocks, closed=chain.closed, **errors)]
    generator = csr_matrix(total)
    if chain.closed:
        if chain.blocks == 1:
            rows.append(_spectrum(chain, waves, central, total, method, strength))
        rows.extend(_periodic(chain, waves, generator))
    else:
        rows.extend(
            _packets(chain, waves, generator, csr_matrix(strength * volume), csr_matrix(faces))
        )
    return rows


def suite(ns, method, strength):
    """Run one resolution with separate mathematical and suppression checks."""
    if not jax.config.x64_enabled:
        raise ValueError("Checkerboard verification requires FP64")
    if ns < 10 or strength < 0 or not np.isfinite(strength):
        raise ValueError("Expected ns >= 10 and a finite nonnegative strength")
    rows = []
    if ns % 2 == 0:
        rows.append(driven(ns, method, strength))
    for chain in (Chain(ns), Chain(ns, 2), Chain(ns, 2, False)):
        rows.extend(slab_cases(chain, method, strength))
    return {
        "ns": ns,
        "sbp_damping": method,
        "sbp_disp": strength,
        "precision": "fp64",
        "parallel_closure": "sbp_4_2_linked",
        "sbp_origin": "frozen",
        "backend": "jax",
        "device": jax.devices()[0].device_kind,
        "checks": assess(rows, method, strength),
        "rows": rows,
    }


def assess(rows, method, strength):
    """Separate the driven suppression criterion from the discrete identities."""
    checks = {}
    for row in rows:
        case = row["case"]
        if case == "operator":
            label = f"{row['blocks']} blocks " + ("closed" if row["closed"] else "open")
            checks[label] = max(row["central"], row["damping"]) < 1e-10 and row["balance"] < 1e-11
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
            if method == "upwind" or strength == 0:
                checks[f"polarization {row['c']}"] = row["other_peak"] < 1e-20
        if case == "CB5":
            checks[f"budget {row['c']} seeded={row['seeded']}"] = abs(row["defect"]) < 1e-6
    return checks


def refinement(coarse, fine):
    """Compare like parities at fixed physical and highest available wavenumbers."""
    a, b = coarse["ns"], fine["ns"]
    settings = ("sbp_damping", "sbp_disp")
    if (
        a >= b
        or a % 2 != b % 2
        or any(not np.array_equal(coarse.get(k), fine.get(k)) for k in settings)
    ):
        raise ValueError("Expected increasing grids of like parity with the same damping")
    checks = {}
    for first, last in zip(coarse["rows"], fine["rows"], strict=True):
        if first["case"] != last["case"]:
            raise ValueError("Inconsistent case lists")
        if first["case"] == "CB4":
            label = f"{first['blocks']} blocks c={first['c']}"
            checks["transit " + label] = last["transit_error"] < first["transit_error"]
            for field in ("g", "phi", "apar"):
                checks[field + " high " + label] = last[field]["high"] < first[field]["high"]
        if first["case"] == "CB3" and coarse["sbp_disp"] > 0:
            order = 2 if coarse["sbp_damping"] == "curvature" else 3
            for u, v in zip(first["branches"], last["branches"], strict=True):
                for name, k in (("smooth", 1), ("cutoff", -1)):
                    ratio = (
                        b
                        / a
                        * (np.sin(last["theta"][k] / 2) / np.sin(first["theta"][k] / 2))
                        ** (2 * order)
                    )
                    checks[f"{name} c={u['c']}"] = np.isclose(
                        v["decay"][k],
                        ratio * u["decay"][k],
                        rtol=1e-6,
                        atol=1e-13 * b * abs(u["c"]),
                    )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", type=int, nargs="+", default=[16, 17, 32, 33])
    parser.add_argument("--damping", choices=("curvature", "upwind"), default="upwind")
    parser.add_argument("--strength", type=float, default=0.1)
    args = parser.parse_args()
    enable_x64()
    previous = {}
    for ns in args.ns:
        result = suite(ns, args.damping, args.strength)
        if ns % 2 in previous:
            coarse = previous[ns % 2]
            result["refinement"] = {"from_ns": coarse["ns"], "checks": refinement(coarse, result)}
        previous[ns % 2] = result
        print(json.dumps(result, default=lambda x: x.tolist(), allow_nan=False), flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
