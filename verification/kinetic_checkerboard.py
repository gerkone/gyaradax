"""Kinetic checkerboards on the production electrostatic stage and nonlinear bracket."""

from dataclasses import replace
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import block_diag, eigvalsh, expm

from gyaradax.backends import create_ops
from gyaradax.operators.precompute import stage_coefficients
from verification import coupling, wave_run, wave_theory
from verification.checkerboard_theory import (
    CB7_FLOOR,
    carrier,
    charge_response,
    electrostatic_stage,
    growing_drift,
    kinetic_modes,
    kinetic_roots,
)

CB7_K = 0.25


def _error(actual, expected):
    return np.max(abs(actual - expected)) / max(1.0, np.max(abs(expected)))


def _energy_growth(chain, b, polar, total):
    """Largest free-energy growth rate over all states, relative to the norm of the generator."""
    metric = np.eye(4) + b[:, :, None] * b[:, None, :] / polar[:, None, None]
    weight = block_diag(*(chain.norm[:, None, None] * metric))
    power = weight @ total
    return eigvalsh(power + power.conj().T, weight)[-1] / np.linalg.norm(total, 2)


class Production:
    """Supply collocated launches, reference matrices and measurements to CB1 and CB6 to CB9."""

    axis_correction = False

    def __init__(self, chain):
        self.chain = chain

    @staticmethod
    def geometry(g):
        return g

    electrostatic = staticmethod(electrostatic_stage)

    def modes(self):
        return kinetic_modes(self.chain)

    @staticmethod
    def lift(velocity, profile):
        return velocity

    @staticmethod
    def transfer(g, p):
        ops = create_ops(stage_coefficients(g, p), p)

        def evaluate(u):
            rate = ops.nonlinear_term_iii(u, ops.compute_fields(u, g, p)[0])
            return rate, ops.compute_fields(rate, g, p)[0]

        return evaluate

    @staticmethod
    def driven(g, p, pre, dt, substeps):
        from verification.sbp_slab import evolve

        ops = create_ops(pre, p)

        def potential(u):
            return ops.compute_fields(u, g, p)[0][:, 0, 0]

        def step(u):
            return evolve(u, g, p, pre, dt, substeps)

        return potential, step

    @staticmethod
    def probe(chain, method, strength, point, grid, scale, states, shear=0.0):
        """Measure fields and both RHS operators on a batch of physical distributions."""

        def setup(d):
            g, p, pre = wave_run.setup(
                point, grid, method, d, 1, chain.closure, ffun=scale, shear=shear
            )
            return g, p, create_ops(pre, p)

        g, p, ops = setup(strength)
        _, undamped, free = setup(0.0) if strength else (g, p, ops)

        def stage(state):
            f = state[..., None, None]
            phi = ops.compute_fields(f, g, p)[0]
            central = free.linear_rhs(f, phi, undamped)
            total = ops.linear_rhs(f, phi, p)
            return phi[:, 0, 0], central[..., 0, 0], total[..., 0, 0]

        values = jax.device_get(jax.jit(jax.vmap(stage))(jnp.asarray(states, dtype=jnp.complex128)))
        if not all(np.isfinite(v).all() for v in values):
            raise FloatingPointError("Nonfinite kinetic probe")
        return values


def _matrices(chain, method, strength, k, me, q, shear, experiment):
    """Probe every column of the periodic two-velocity slab, including local FLR variation."""
    n = chain.size
    point = wave_theory.model("K2", k=k, me=me)
    grid = {"ns": n, "nvpar": 2, "nmu": 1, "vpmax": 2.0}
    scale = 1 / (2 * np.pi * q)
    theta = 2 * np.pi * ((np.arange(n) + 0.5) / n - 0.5)
    radius = k * np.sqrt(1 + (shear * theta) ** 2)
    form = chain.form(method)
    b, polar, field, central, loss = experiment.electrostatic(
        chain, form, radius, me, scale, strength
    )
    # all four velocity nodes have the same kinetic mass
    lift = charge_response(k, me, 2, 1, 2.0)[2].item(0)
    states = lift * np.eye(4 * n).reshape(4 * n, n, 2, 2, 1).transpose(0, 2, 3, 4, 1)
    phi, free, damped = experiment.probe(chain, method, strength, point, grid, scale, states, shear)

    def matrix(a):
        return np.moveaxis(a, -1, 1).reshape(4 * n, 4 * n).T / lift

    free, total = matrix(free), matrix(damped)
    errors = {
        "field": _error(phi.T, field),
        "central": _error(free, central),
        "damping": _error(free - total, loss),
    }
    return errors, b, polar, phi.T, total, central - loss


def _trace(generator, initial, times):
    """Sample a constant generator on a uniform grid by exponential propagation."""
    step = expm(generator * times[1])
    path = [initial]
    for _ in times[1:]:
        path.append(step @ path[-1])
    return np.stack(path)


def separation(experiment, method, strength, k, me):
    """CB6. Differential damping of cancelling gyroaveraged ion and electron charges."""
    chain = experiment.chain
    n = chain.size
    errors, b, polar, field, total, reference = _matrices(
        chain, method, strength, k, me, 1, 0, experiment
    )
    seed = carrier(chain)
    initial = (seed[:, None] * np.array([1, 1, -1, -1]) / (2 * b)).ravel()
    speed_ratio = 1 / np.sqrt(me)
    # use a common window centred on the raw fourth-difference peak
    cell_time = 2 * np.pi / n
    ratio = np.log(speed_ratio) / (speed_ratio - 1) if speed_ratio != 1 else 1.0
    duration = 1.5 * ratio * cell_time / strength if strength else cell_time
    times = np.linspace(0, duration, 65)
    path = _trace(total, initial, times)
    phi = path @ field.T
    derived = {"trajectory": _error(path, _trace(reference, initial, times))}
    charge = (path.reshape(len(times), n, 4) * b).reshape(len(times), n, 2, 2).sum(-1)
    rates = chain.form(method).nyquist_rates
    if rates is not None and n % 2 == 0:
        exact = np.exp(-times[:, None] * rates(n, me, strength)) * [1, -1]
        errors["species"] = _error(charge, exact[:, None, :] * seed[None, :, None])
        errors["potential"] = _error(phi * polar, exact.sum(1)[:, None] * seed)
    power = (abs(path.reshape(len(times), n, 4)) ** 2).sum(-1) + polar * abs(phi) ** 2
    energy = power @ chain.norm
    amp = np.sqrt(abs(phi) ** 2 @ chain.norm)
    peak = np.argmax(amp)
    rate = (total @ initial).reshape(n, 4)
    derivative = 2 * np.sum((initial.reshape(n, 4).conj() * rate).real, axis=1) @ chain.norm
    projection = charge[peak].T @ (chain.norm * seed.conj())
    return {
        "case": "CB6",
        "k": k,
        "me": me,
        "errors": errors,
        "derived": derived,
        "energy_growth": _energy_growth(chain, b, polar, total),
        "duration": duration,
        "peak_time": times[peak],
        "peak_phi": amp[peak],
        "peak_charge": polar[0] * amp[peak],
        "peak_species": np.stack((projection.real, projection.imag), axis=1),
        "peak_energy_gain": energy.max() / energy[0],
        "energy_gain": energy[-1] / energy[0],
        "initial_energy_rate": derivative / energy[0],
        "constant_phi_peak": np.max(abs(phi @ chain.norm)),
    }


def _branch(roots, electron):
    """Report the dominant response and the other competing frequencies."""
    return {
        "omega": roots[0].real,
        "gamma": roots[0].imag,
        "electron_charge": [electron.real, electron.imag],
        "competitors": [{"omega": w.real, "gamma": w.imag} for w in roots[1:]],
    }


def _gaussian(point, kpar):
    """Find the dominant Gaussian root and check it against the independent wave response."""
    y, wy, x, wx = wave_theory.quadrature(48)
    v = np.r_[-np.sqrt(x), np.sqrt(x)]
    gyro = np.array([s[1] * wave_theory.gyro(point.k, s, y)[0] for s in point.species])
    b = gyro[:, None, :] * np.sqrt(np.tile(wx, 2)[:, None] * wy / 2)
    roots, _ = kinetic_roots(point, kpar, v, np.sqrt(y), b, 2 - np.sum(b**2))
    matrix, moments = wave_theory.response(point, roots[0], kpar=abs(kpar))
    if not abs(matrix[0, 0]) < 1e-10:
        raise ValueError("Gaussian dispersion root failed the wave response check")
    return _branch(roots, -moments[len(wave_theory.MOMENTS), 0])


def _continuum(point, kpar):
    """Keep the finite-grid comparisons available when the contour is unresolved."""
    try:
        count, root, electron = growing_drift(point, abs(kpar))
    except ValueError as exc:
        return {"unresolved": str(exc)}
    if count != 1:
        return {"count": count, "floor": CB7_FLOOR}
    return {
        "count": count,
        "omega": root.real,
        "gamma": root.imag,
        "electron_charge": [electron.real, electron.imag],
    }


def velocity_options(parser):
    """Select the cell quadrature used for CB7 launches and measurements."""
    parser.add_argument("--nvpar", type=int, default=32, help="CB7 parallel velocity cells")
    parser.add_argument("--nmu", type=int, default=64, help="CB7 perpendicular velocity cells")


def dispersion(experiment, method, strength, me, nvpar, nmu):
    """CB7. Separate the derivative error from velocity quadrature and RHS errors."""
    chain = experiment.chain
    point = wave_theory.model("K7", k=CB7_K)
    point = replace(point, adiabatic=0.0, species=(*point.species, (me, -1, 1, 1, 0, 0)))
    if nvpar < 2 or nmu < 1:
        raise ValueError("CB7 requires nvpar >= 2 and nmu >= 1")
    grid = {"ns": chain.size, "nvpar": nvpar, "nmu": nmu, "vpmax": 4.0}
    v, u, lift, b, polar = charge_response(
        point.k, me, nvpar, nmu, grid["vpmax"], experiment.axis_correction
    )
    fundamental = 0.1 * np.sqrt(me)
    scale = fundamental / (2 * np.pi)

    @cache
    def references(kpar):
        roots, velocity = kinetic_roots(point, kpar, v, u, b, polar)
        branch = _branch(roots, np.sum(b[1] * velocity[1]))
        try:
            gaussian = _gaussian(point, kpar)
            if not all(np.isfinite(v) for v in jax.tree.leaves(gaussian)):
                raise FloatingPointError("Nonfinite Gaussian response")
        except (ValueError, FloatingPointError) as exc:
            gaussian = {"unresolved": str(exc)}
        return branch, gaussian, lift * velocity

    modes = list(experiment.modes())
    states, rows = [], []
    for label, harmonic, k, profile in modes:
        effective = scale * k
        physical = fundamental * harmonic
        try:
            discrete, gaussian_effective, velocity = references(effective)
            target, gaussian_physical, _ = references(physical)
        except ValueError as exc:
            raise FloatingPointError(f"Unresolved {label} dispersion root: {exc}") from exc
        velocity = experiment.lift(velocity, profile)
        states.append(velocity[..., None] * profile)
        rows.append(
            {
                "case": "CB7",
                "mode": label,
                "harmonic": harmonic,
                "kpar_effective": effective,
                "kpar_physical": physical,
                "high": chain.diagnostics(profile)["high"],
                "discrete": discrete,
                "physical": target,
                "gaussian_effective": gaussian_effective,
                "gaussian_physical": gaussian_physical,
                "continuum_effective": _continuum(point, effective),
                "continuum_physical": _continuum(point, physical),
                "grid": grid,
                "me": me,
                "k": point.k,
            }
        )
    phi, free, total = experiment.probe(chain, method, strength, point, grid, scale, states)
    for i, (_, _, _, profile) in enumerate(modes):
        row = rows[i]
        lam = row["discrete"]["gamma"] - 1j * row["discrete"]["omega"]
        row["errors"] = {
            "field": _error(phi[i], profile),
            "eigenpair": _error(free[i], lam * states[i]),
        }
        projection = profile * chain.norm
        undamped = np.einsum("avm,avms->s", b / lift, free[i]) / polar
        measured_rate = np.vdot(projection, undamped)
        row.update(omega=-measured_rate.imag, gamma=measured_rate.real)
        electron = np.einsum("vm,vms->s", b[1] / lift, free[i, 1]) / lam
        measured = np.vdot(projection, electron)
        row["electron_charge"] = [measured.real, measured.imag]
        dphi = np.einsum("avm,avms->s", b / lift, total[i]) / polar
        rate = np.vdot(projection, dphi)
        x = states[i] / lift[..., None]
        h = (x + b[..., None] * phi[i]) * chain.norm
        power = np.vdot(h, x).real
        damping = (total[i] - free[i]) / lift[..., None]
        row.update(
            damping_work=2 * np.vdot(h, damping).real / power,
            initial_gamma=rate.real,
            initial_omega=-rate.imag,
            off_mode=np.linalg.norm(dphi - rate * profile) / np.linalg.norm(profile),
        )
    return rows


def transfer(experiment, method, strength):
    """CB8. Multiply the two N3 parent profiles and check the full bracket and zonal field.

    Both are local along the line. The closure enters only through the carrier.
    """
    chain = experiment.chain
    n = chain.size
    g, p = coupling.kinetic_slab(6, 3, ns=n, width=2, ny=2, electromagnetic=False)
    g = experiment.geometry(g)
    native = chain.closure == "native"
    p = replace(
        p,
        parallel_closure=chain.closure,
        sbp_damping=method,
        sbp_disp=None if native else strength,
        disp_par=strength if native else None,
    )
    evaluate = experiment.transfer(g, p)
    initial, potential, rhs = coupling.zonal_triad(g)
    target = rhs(0, initial.ravel()).reshape(initial.shape)
    coefficient = potential(target)[2]
    base = coupling.triad_spectrum(initial, n)
    result = coupling.triad_spectrum(target, n)
    seed = carrier(chain)
    rows = []
    for label, a, b in (("smooth", 1, 1), ("mixed", 1, seed), ("pair", seed, seed)):
        state = base.copy()
        state[..., 3, 1] *= a
        state[..., 1, 1] *= np.conj(b)
        u = jnp.asarray(state)
        rate, field = evaluate(u)
        zonal = np.asarray(field[:, 4, 0])
        if not np.isfinite(rate).all() or not np.isfinite(zonal).all():
            raise FloatingPointError("Nonfinite zonal transfer")
        expected = result.copy()
        expected[..., 4, 0] *= a * b
        expected[..., 0, 0] *= np.conj(a * b)
        errors = {
            "bracket": _error(np.asarray(rate), expected),
            "zonal": _error(zonal, coefficient * a * b),
        }
        rows.append(
            {"case": "CB8", "parents": label, "errors": errors, "zonal": chain.diagnostics(zonal)}
        )
    return rows


def connection(experiment, method, strength, k, me, shear):
    """CB9. Check local shear response and inverse connection-length scaling at fixed metric."""
    chain = experiment.chain
    rows = []
    for q in (1, 4):
        errors, b, polar, phi, stage, _ = _matrices(
            chain, method, strength, k, me, q, shear, experiment
        )
        if q == 1:
            baseline = stage
        seed = carrier(chain)
        ion = np.zeros_like(b, dtype=complex)
        ion[:, :2] = seed[:, None] / (2 * b[:, :2])
        response = phi @ ion.ravel()
        derived = {
            "scaling": _error(q * stage, baseline),
            "polarization": _error(response, seed / polar),
        }
        rows.append(
            {
                "case": "CB9",
                "q": q,
                "shear": shear,
                "k": k,
                "me": me,
                "errors": errors,
                "derived": derived,
                "energy_growth": _energy_growth(chain, b, polar, stage),
                "phi_peak": np.max(abs(response)),
                "phi": chain.diagnostics(response),
            }
        )
    return rows
