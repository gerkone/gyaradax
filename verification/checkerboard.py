"""Checkerboard cases on the JAX linear, nonlinear and RK4 paths.

Each case is a generator of rows with an observable, its reference and the measured value.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import simpson
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.special import i0e

from gyaradax.backends import create_ops
from gyaradax.operators.fields import g_to_f
from gyaradax.operators.precompute import stage_coefficients
from verification import kinetic_checkerboard as kinetic
from verification import orbit_run, orbit_theory, wave_run, wave_theory
from verification.checkerboard_theory import Chain, Polarizations, carrier
from verification.sbp_slab import relink


def observed(name, measured, reference=0.0):
    return {"observable": name, "reference": reference, "measured": measured}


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


def driven(operator, ns, *, nvpar=32, nmu=32, step_factor=1):
    """Evolve separate physical and spurious launches of the K7 mode to resolve transfer."""
    if ns % 2:
        raise ValueError("An odd grid has no extra null mode")
    chain = operator.chain(ns)
    seed = carrier(chain)
    profiles = np.stack((np.ones(ns), seed))
    point = wave_theory.model("K7")
    w = wave_theory.frequency(point)
    grid = {"ns": ns, "nvpar": nvpar, "nmu": nmu, "vpmax": 4.0}
    geom, p = wave_run.inputs(operator, point, grid)
    vp = np.asarray(geom["vpgr"])[:, None]
    y = 2 * np.asarray(geom["mugr"])[None, :]
    fm = np.exp(-(vp**2) - y) / np.pi**1.5
    velocity = fm * wave_theory.distribution(point, w, vp, y)[0]
    initial = jnp.asarray((velocity[..., None] * profiles[:, None, None, :])[..., None, None])
    if not isinstance(step_factor, int) or step_factor < 1:
        raise ValueError("Expected a positive timestep subdivision factor")
    substeps = step_factor * ((ns + 31) // 32)
    dt = 1 / (32 * substeps)

    potential, step = operator.stepper(geom, p, dt, substeps)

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


def _probe(operator, chain, waves):
    """Probe all input cells and characteristics, including the field solve.

    Returns:
        Central and damped generators in characteristic coordinates, and the
        largest errors of the field solve, velocity span and Fourier support.
    """
    ns = chain.ns
    if chain.blocks != 2 and not (chain.closed and chain.blocks == 1):
        raise ValueError("Expected a periodic block or a linked P4 pair")

    meta = orbit_run.configuration("P4", ns=ns)
    geom, p, ix = orbit_run.setup(meta, operator)
    undamped = orbit_run.setup(meta, operator.undamped)[1]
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


@dataclass
class Slab:
    """Measured generators in characteristic coordinates with their analytic weak forms."""

    chain: Chain
    waves: Polarizations
    central: np.ndarray
    total: np.ndarray
    volume: np.ndarray
    faces: np.ndarray
    errors: dict


def slab(operator, ns, blocks=1, closed=True):
    """Compare the full reduced operator with theory before measuring trajectories."""
    if ns < 10:
        raise ValueError("The interior symbol needs at least ten cells per block")
    chain, waves = operator.chain(ns, blocks, closed), Polarizations()
    central, total, errors = _probe(operator, chain, waves)
    ref, volume, faces = waves.matrices(chain, operator.form)
    volume = operator.strength * volume
    weight = np.tile(chain.norm, 4)[:, None]
    stage = weight * total
    errors = {
        "probe": max(errors.values()),
        "central_rate": np.max(abs(weight * central - ref)),
        "damping_rate": np.max(abs(weight * (central - total) - volume)),
        "energy_balance": np.max(abs(stage + stage.T + faces + volume + volume.T)),
    }
    return Slab(chain, waves, central, total, volume, faces, errors)


def _identities(errors):
    for name, error in errors.items():
        yield observed(name, error)


def _path(generator, mode, seed, duration, count):
    """Propagate the measured semidiscrete operator without an RK error."""
    size = len(seed)
    initial = np.zeros((4, size), dtype=seed.dtype)
    initial[mode] = seed
    values = expm_multiply(generator, initial.ravel(), start=0, stop=duration, num=count + 1)
    return values.reshape(count + 1, 4, size)


def spectrum(slab, form, strength):
    """Record the complex Rayleigh quotient and the non-Fourier remainder of every harmonic."""
    chain, waves = slab.chain, slab.waves
    n = chain.size
    k = np.arange(n // 2 + 1)
    theta = 2 * np.pi * k / n
    modes = np.exp(1j * theta[:, None] * np.arange(n))
    order, matrix = form.order, form.wave_power(waves)
    branches = []
    for i, c in enumerate(waves.c):
        sl = slice(i * n, (i + 1) * n)
        expected = strength * matrix[i, i] * chain.ns * (2 * np.sin(theta / 2)) ** (2 * order)
        response = modes @ slab.total[sl, sl].T
        rate = np.sum(modes.conj() * response * chain.norm, axis=1)
        interior = modes @ slab.central[sl, sl][n // 2] / modes[:, n // 2]
        fd4 = 4 / 3 * np.sin(theta) - np.sin(2 * theta) / 6
        remainder = np.sqrt(abs(response - rate[:, None] * modes) ** 2 @ chain.norm)
        crossing = abs(c) * chain.ns
        branches.append(
            {
                "symbol": np.max(abs(interior / (-1j * c * chain.ns) - fd4)),
                # the second term allows for roundoff of the central part
                "projected_damping": np.max(
                    abs(-rate.real - expected) / (expected + 1e-4 * crossing)
                ),
                "remainder": np.max(remainder) / crossing,
                "fundamental_loss": -2 * rate[1].real / abs(c),
            }
        )
    return branches


def _work(form, flat, dt):
    rate = np.sum(flat.conj() * (form @ flat.T).T, axis=1).real
    return simpson(rate, dx=dt)


def packets(slab):
    """Account for the volume and boundary work of fast and slow packets on an open pair."""
    chain, waves = slab.chain, slab.waves
    generator, volume, faces = map(csr_matrix, (slab.total, slab.volume, slab.faces))
    x = (np.arange(chain.size) + 0.5) / chain.ns - 0.5
    packet = orbit_theory.packet(x)
    count = 16 * chain.size
    exact = orbit_theory.packet_energy(chain.blocks, np.linspace(0, chain.blocks, count + 1))
    for i in (0, 2):
        for seeded in (False, True):
            seed = packet * (-1.0) ** np.arange(chain.size) if seeded else packet
            duration = chain.blocks / waves.c[i]
            path = _path(generator, i, seed, duration, count)
            power = np.sum(abs(path) ** 2 @ chain.norm, axis=1)
            flat = path.reshape(count + 1, -1)
            loss = _work(2 * volume, flat, duration / count) / power[0]
            boundary = _work(faces, flat, duration / count) / power[0]
            yield {
                "seeded": seeded,
                "volume": loss,
                "defect": 1 - loss - boundary - power[-1] / power[0],
                "energy_error": np.max(abs(power / power[0] - exact)),
            }


def null_mode(operator, ns, nvpar, nmu, **options):
    """CB1. Drive the extra null mode next to the physical mode."""
    row = driven(operator, ns, nvpar=nvpar, nmu=nmu, **options)
    yield observed("isolation", max(row["transfer_from_constant"], row["transfer_to_constant"]))
    # only a carrier in the kernel of the derivative follows the constant profile
    if operator.strength == 0 and operator.chain(ns).spurious.shape[1]:
        yield observed("undamped_copy", row["trace_error"])
    for key in ("gamma", "omega"):
        yield observed(key, row["physical"][key], row[key + "_ref"])
    yield observed("fit_residual", row["physical"]["residual"])
    yield observed("null_growth_rate", row["net_gamma"])
    yield observed("null_energy_gain", row["energy_gain"])


def carrier_decay(operator, ns):
    """CB2. Propagate the grid-scale carrier of each branch for ten cell crossings."""
    s = slab(operator, ns)
    yield from _identities(s.errors)
    seed = carrier(s.chain)
    generator = csr_matrix(s.total)
    rows = []
    for i, c in enumerate(s.waves.c):
        path = _path(generator, i, seed, 10 / (ns * abs(c)), 40)
        energy = abs(path) ** 2 @ s.chain.norm
        fields = np.sqrt(abs(s.waves.fields @ path) ** 2 @ s.chain.norm)
        rows.append(
            (
                np.sqrt(np.delete(energy, i, axis=1).sum(axis=1).max() / energy[0].sum()),
                np.sqrt(energy[-1].sum() / energy[0].sum()),
                (fields / fields[0]).max(),
            )
        )
    transfer, amplitude, peak = np.max(rows, axis=0)
    yield observed("opposite_waves", transfer)
    yield observed("energy_growth", max(0.0, amplitude - 1))
    yield observed("remaining_amplitude", amplitude)
    yield observed("field_peak", peak)


def symbol(operator, ns):
    """CB3. Compare the derivative and the damping of every harmonic with their symbols."""
    s = slab(operator, ns)
    yield from _identities(s.errors)
    branches = spectrum(s, operator.form, operator.strength)
    for name in branches[0]:
        yield observed(name, max(branch[name] for branch in branches))


def transit(operator, ns):
    """CB4. Propagate the fundamental once around one block and around a linked pair."""
    slabs = [slab(operator, ns, blocks) for blocks in (1, 2)]
    yield from _identities({k: max(s.errors[k] for s in slabs) for k in slabs[0].errors})
    for prefix, s in zip(("", "linked_"), slabs, strict=True):
        chain = s.chain
        harmonic = np.exp(2j * np.pi * np.arange(chain.size) / chain.size)
        generator = csr_matrix(s.total)
        errors, high = [], []
        for i, c in enumerate(s.waves.c):
            final = _path(generator, i, harmonic, chain.blocks / abs(c), 16)[-1]
            high += [chain.diagnostics(u)["high"] for u in (final, *(s.waves.fields @ final))]
            final[i] -= harmonic
            errors.append(np.sqrt(np.sum(abs(final) ** 2 @ chain.norm) / chain.blocks))
        yield observed(prefix + "transit_error", max(errors))
        yield observed(prefix + "upper_band_fraction", max(high))


def open_packets(operator, ns):
    """CB5. Balance the energy of packets that leave an open pair of blocks."""
    s = slab(operator, ns, 2, closed=False)
    yield from _identities(s.errors)
    rows = list(packets(s))
    smooth, seeded = ([r for r in rows if r["seeded"] == flag] for flag in (False, True))
    yield observed("energy_budget", max(abs(r["defect"]) for r in rows))
    yield observed("packet_energy", max(r["energy_error"] for r in smooth))
    yield observed("smooth_volume_loss", max(r["volume"] for r in smooth))
    yield observed("carrier_volume_loss", min(r["volume"] for r in seeded))


def charge_separation(operator, ns, k, me):
    """CB6. Damp cancelling ion and electron charges at different rates."""
    row = kinetic.separation(operator, ns, k, me)
    yield from _identities(row["errors"])
    yield observed("energy_growth", max(0.0, row["energy_growth"]))
    for key in ("peak_charge", "peak_phi", "peak_energy_gain"):
        yield observed(key, row[key])


def _distance(row, reference):
    """Largest relative error of the complex frequency and the electron charge."""
    pairs = [
        [complex(r["omega"], r["gamma"]), complex(*r["electron_charge"])] for r in (row, reference)
    ]
    measured, target = np.array(pairs)
    return np.max(abs(measured - target) / abs(target))


def kinetic_response(operator, ns, nvpar, nmu, me):
    """CB7. Compare driven modes with the cell, spatial and Maxwellian dispersion roots."""
    rows = kinetic.dispersion(operator, ns, me, nvpar, nmu)
    yield from _identities({k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]})
    for row in rows:
        mode = row["mode"]
        if mode != "constant" and (row["high"] > 0.5) == (mode == "resolved"):
            raise ValueError(f"The {mode} mode lies in the wrong band")
        if mode == "resolved":
            target = 0.1 * np.sqrt(me)
            yield observed("resolved_wavenumber", row["kpar_effective"] / target, 1.0)
        references = {"velocity": row["continuum_effective"]}
        # both wavenumbers of the constant mode vanish
        if mode != "constant":
            references.update(spatial=row["physical"], combined=row["continuum_physical"])
            if "unresolved" not in row["gaussian_physical"]:
                yield observed(mode + "_gaussian_growth", row["gaussian_physical"]["gamma"])
        for comparison, reference in references.items():
            name = f"{mode}_{comparison}"
            if reference.get("count", 1) == 0:
                excess = max(0.0, row["gamma"] - reference["floor"])
                yield observed(name + "_excess_growth", excess)
            elif "unresolved" in reference or reference.get("count", 1) > 1:
                reason = reference.get("unresolved", "several growing roots")
                yield {"observable": name, "unresolved": reason}
            else:
                yield observed(name, _distance(row, reference))
        yield observed(mode + "_growth", row["gamma"])
        if operator.strength:
            yield observed(mode + "_damped_growth", row["initial_gamma"])


def zonal_transfer(operator, ns):
    """CB8. Multiply smooth and grid-scale parents in the nonlinear bracket."""
    rows = kinetic.transfer(operator, ns)
    yield from _identities({k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]})
    for row in rows:
        yield observed(row["parents"] + "_upper_band", row["zonal"]["high"])


def connection_length(operator, ns, k, me, shear):
    """CB9. Scale the connection length on a sheared metric."""
    rows = kinetic.connection(operator, ns, k, me, shear)
    yield from _identities({k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]})
    yield observed("energy_growth", max(0.0, *(r["energy_growth"] for r in rows)))
    yield observed("phi_peak", rows[0]["phi_peak"])
    yield observed("phi_upper_band", rows[0]["phi"]["high"])
