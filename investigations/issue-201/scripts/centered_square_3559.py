"""Measure damping work or restart the fast checkpoint with the centered square on deck 3559.

Arguments: points per turn, archive timestep, output directory, then
'checkpoint-work', 'end-work', or 'restart' followed by a model (native, square-only,
centered-square, open-flux). Run with the archive paths described in e1-weak-polarization.md.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gyaradax.operators.open_orbit import OpenOrbit, without_native_orbit

import compare as m
from centered_square import inverse_weight, scalar_square

out = Path(sys.argv[3])
previous = m.source.parents[2] / 'issue201-entire-charge.HXHd0Q9c'
ns = 3 * m.points
center = jnp.asarray(m.pre['par_stencil_class']) == 2
np.testing.assert_array_equal(center.ravel(), (np.arange(ns) >= 2) & (np.arange(ns) < ns-2))
kappa = m.p.disp_par * m.pre['abs_dum2_par'] / (12 * m.pre['sgr_dist'])
charge_weight = m.pre['phi_weight']
polarization = -m.pre['phi_diag']


def damping(f, *, weight_charge=True):
    """Centered square on the centered rows, native damping on the four end rows."""
    native = m.stencil(f, jnp.zeros_like(polarization))
    raw = scalar_square(f, m.w, kappa, periodic=False)
    if weight_charge:
        raw = inverse_weight(raw, m.u, charge_weight, polarization)
    return jnp.where(center, raw, native)


@partial(jax.jit, static_argnames=('weight_charge',))
def direct(g, *, weight_charge=True):
    f, phi, apar = m.fields(g)
    return (m.ops_off.linear_rhs(f, phi, m.geo, m.off, m.pre_off, apar=apar)
            + damping(f, weight_charge=weight_charge))


def checkpoint_work():
    """Split the damping work on the same saved nonzonal fast state in every model."""
    if m.points != 32 or m.cfg.solver.non_linear:
        raise ValueError("This budget requires the original linear 32-point deck")
    np.testing.assert_allclose(np.loadtxt(Path(m.cfg.run.data_dir) / 'krho').reshape(-1), [.07])
    state = m.initial('checkpoint')
    f, phi, apar = m.fields(state)
    if phi.shape[-1] != 1:
        raise ValueError("Expected the single binormal harmonic of deck 3559")

    def energy_pair(df, dphi, dapar):
        return (jnp.vdot(m.w*f, df).real
                + jnp.vdot(m.vol*m.pol*phi.ravel(), dphi.ravel()).real
                + jnp.vdot(m.vol*m.mag*apar.ravel(), dapar.ravel()).real)

    twice_energy = energy_pair(f, phi, apar)
    physical = m.ops_off.linear_rhs(f, phi, m.geo, m.off, m.pre_off, apar=apar)
    other_work = float(energy_pair(*m.fields(physical)) / twice_energy)
    rows = []
    native = m.stencil(f, jnp.zeros_like(polarization))
    for model, d in [('native', native), ('centered-square', damping(f))]:
        kinetic = float(jnp.vdot(m.w*f, d).real / twice_energy)
        electric = float(jnp.vdot(phi, m.charge(d)).real / twice_energy)
        rhs = m.rhs(state) if model == 'native' else direct(state)
        total = float(energy_pair(*m.fields(rhs)) / twice_energy)
        np.testing.assert_allclose(kinetic + electric + other_work, total, atol=1e-10, rtol=0.)
        rows.append((model, kinetic, electric, kinetic + electric, other_work, total))
    with (out / '3559-checkpoint-work.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['model', 'kinetic_damping_work', 'electric_damping_work',
                         'net_damping_work', 'other_rhs_work', 'total_amplitude_rate'])
        writer.writerows(rows)


def end_work():
    """Test the coupled equations and both closures on two fixed kinetic states."""
    if m.points != 32:
        raise ValueError("Both saved states require 32 points per turn")
    envelopes = np.loadtxt(previous/'witness-32-0.csv', delimiter=',', skiprows=1)
    witness = m.u * envelopes.T.reshape(2, 1, 1, ns, 1, 1)
    states = [('fast_checkpoint', m.initial('checkpoint')), ('free_end_witness', witness)]
    with (out/'3559-single-square-work.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['state', 'mixed_work', 'whole_work', 'curvature_loss',
                         'mixed_electric_work', 'whole_electric_work', 'relative_field_rate_error'])
        for name, g in states:
            f, phi, _ = m.fields(g)
            h = f + m.u*phi
            energy = jnp.vdot(m.w*h, g).real
            raw = scalar_square(f, m.w, kappa, periodic=False)
            mixed = damping(f)
            whole = inverse_weight(raw, m.u, charge_weight, polarization)
            field_rate = jnp.sum(charge_weight*raw, axis=(0, 1, 2)) / (
                polarization + jnp.sum(charge_weight*m.u, axis=(0, 1, 2)))
            actual_rate = m.fields(whole)[1]
            field_error = jnp.linalg.norm(actual_rate-field_rate)/jnp.linalg.norm(field_rate)
            assert field_error < 1e-10
            square_loss = jnp.sum((m.w*kappa)[:, :, :, 1:-1] * abs(jnp.diff(f, n=2, axis=3))**2)
            work = [jnp.vdot(m.w*h, term).real/energy for term in (mixed, whole)]
            electric = [jnp.vdot(phi, m.charge(term)).real/energy for term in (mixed, whole)]
            np.testing.assert_allclose(work[1], -square_loss/energy, rtol=2e-12)
            writer.writerow([name, *map(float, work), float(square_loss/energy),
                             *map(float, electric), float(field_error)])


def restart(model):
    """Follow the unnormalized native fast checkpoint on its original 96 cells."""
    if m.points != 32:
        raise ValueError("The paired restart requires the native 32-point 3559 grid")
    models = {
        'native': m.rhs,
        'square-only': partial(direct, weight_charge=False),
        'centered-square': direct,
    }
    if model == 'open-flux':
        orbit = OpenOrbit(m.pre, m.w, m.axis(m.p.signz/m.p.tmp, 0) * m.pre['fmaxwl'])
        other = without_native_orbit(m.pre_off, m.pre_off)

        def rhs(g):
            f, phi, apar = m.fields(g)
            return (m.ops_off.linear_rhs(f, phi, m.geo, m.off, other, apar=apar)
                    + damping(f) + orbit(orbit.conjugate(f, phi)))
    else:
        rhs = models[model]
    times = (0, .1, .5, 1, 2, 4, 8, 16)
    if model in ('centered-square', 'open-flux'):
        times += (32, 64, 96, 128)
    if sys.argv[6:] == ["--smoke"]:
        times = (0, m.dt)
    elif sys.argv[6:]:
        raise ValueError("Unexpected restart arguments")
    follow_restart(model, rhs, times)


def follow_restart(model, rhs, times, stepper=None):
    """Evolve the archived fast checkpoint and measure its complex modal residual."""
    dt = m.dt
    state = m.initial('checkpoint')

    def rk4(x):
        k1 = rhs(x)
        k2 = rhs(x + dt*k1/2)
        k3 = rhs(x + dt*k2/2)
        k4 = rhs(x + dt*k3)
        return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6

    step = rk4 if stepper is None else stepper

    @jax.jit
    def advance(g, steps):
        return jax.lax.fori_loop(0, steps, lambda i, x: step(x), g)

    @jax.jit
    def measure(g):
        dg = rhs(g)
        phi = m.fields(g)[1]
        dphi = m.fields(dg)[1]
        rate = jnp.vdot(phi, dphi) / jnp.vdot(phi, phi)
        def residual(x, dx):
            return jnp.linalg.norm(dx - rate*x) / jnp.linalg.norm(dx)
        return jnp.array([jnp.linalg.norm(phi), rate.real, rate.imag,
                          residual(phi, dphi), residual(g, dg)])

    with (out / f'restart-{model}-{dt:g}.csv').open('w', buffering=1, newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['model', 'dt', 'time', 'phi_norm', 'gamma', 'omega',
                         'relative_phi_residual', 'relative_kinetic_residual'])
        previous = 0
        for time in times:
            steps = round(time / dt)
            np.testing.assert_allclose(steps*dt, time, atol=1e-14, rtol=0.)
            if steps > previous:
                state = advance(state, steps - previous)
            row = np.asarray(measure(state))
            if not np.all(np.isfinite(row)):
                raise FloatingPointError((model, time, row))
            writer.writerow([model, dt, time, *row])
            previous = steps


if __name__ == '__main__':
    if sys.argv[4:] == ['end-work']:
        end_work()
    elif sys.argv[4:] == ['checkpoint-work']:
        checkpoint_work()
    elif sys.argv[4:5] == ['restart']:
        restart(sys.argv[5])
    else:
        raise SystemExit(__doc__)
