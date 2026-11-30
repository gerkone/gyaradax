"""Measure work or track full kinetic modes with the new centered rows on deck 3559.

Arguments: points per turn, archive timestep, output directory, then
'work', 'restart' followed by a model (native, square-only, charge-row,
centered-square), or one or more branch names ('slow', 'fast', 'second').
Run with the archive paths described in e1-weak-polarization.md.
"""
import csv
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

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


def damping(f, fraction, *, weight_charge=True):
    native = m.stencil(f, jnp.zeros_like(polarization))
    scalar = scalar_square(f, m.w, kappa, periodic=False)
    raw = native + fraction * (scalar - native)
    if weight_charge:
        raw = inverse_weight(raw, m.u, charge_weight, polarization)
    return jnp.where(center, raw, native)


@partial(jax.jit, static_argnames=('weight_charge',))
def direct(g, alpha, *, weight_charge=True):
    f, phi, apar = m.fields(g)
    return (m.ops_off.linear_rhs(f, phi, m.geo, m.off, m.pre_off, apar=apar)
            + damping(f, alpha, weight_charge=weight_charge))


def restart(model):
    """Follow the unnormalized native fast checkpoint on its original 96 cells."""
    if m.points != 32:
        raise ValueError("The paired restart requires the native 32-point 3559 grid")
    rhs = {
        'native': m.rhs,
        'square-only': partial(direct, alpha=1., weight_charge=False),
        'charge-row': partial(direct, alpha=0.),
        'centered-square': partial(direct, alpha=1.),
    }[model]
    dt = m.dt
    state = m.initial('checkpoint')

    @jax.jit
    def advance(g, steps):
        def step(_, x):
            k1 = rhs(x)
            k2 = rhs(x + dt*k1/2)
            k3 = rhs(x + dt*k2/2)
            k4 = rhs(x + dt*k3)
            return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6
        return jax.lax.fori_loop(0, steps, step, g)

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

    times = (0, .1, .5, 1, 2, 4, 8, 16)
    if model in ('centered-square', 'charge-row'):
        times += (32, 64, 96, 128)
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


def work_table():
    def state(x):
        return m.u * x.reshape(2, 1, 1, ns, 1, 1)

    def conjugate(x):
        return x + m.u * jnp.sum(charge_weight*x, axis=(0, 1, 2)) / polarization

    def project(x):
        return jnp.sum(m.w * m.u * conjugate(x), axis=(1, 2)).ravel()

    @jax.jit
    def column(x):
        f = state(x)
        return jnp.stack([project(f), project(damping(f, 0.)), project(damping(f, 1.))])

    matrices = np.stack([np.asarray(column(x)) for x in np.eye(2*ns)], axis=-1)
    np.testing.assert_allclose(matrices.imag, 0., atol=2e-13)
    gram, old, new = matrices.real
    np.testing.assert_allclose(gram, gram.T, atol=1e-12)
    # Exercise the sign identity outside the real, velocity-even Ritz subspace.
    rng = np.random.default_rng(3559)
    shape = (m.u * jnp.ones_like(charge_weight)).shape
    probe = m.pre['fmaxwl'] * (rng.normal(size=shape) + 1j*rng.normal(size=shape)) * center
    h = conjugate(probe)
    loss = -jnp.sum((m.w*kappa)[..., 1:-1, :, :] * abs(jnp.diff(probe, n=2, axis=3))**2)
    np.testing.assert_allclose(jnp.vdot(m.w*h, damping(probe, 1.)).real, loss, rtol=2e-12)
    with (out/'work.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['zero_cells_per_end', 'state', 'charge_row_work', 'centered_square_work',
                         'native_end_contribution', 'whole_square_work'])
        for cut in (0, 2):
            idx = np.flatnonzero(np.tile((np.arange(ns)>=cut) & (np.arange(ns)<ns-cut), 2))
            block = np.ix_(idx, idx)
            saved = np.loadtxt(previous/f'witness-{m.points}-{cut}.csv', delimiter=',', skiprows=1).T.ravel()
            work = (new + new.T) / 2
            values, vectors = la.eigh(work[block], gram[block], subset_by_index=[len(idx)-1]*2)
            maximizer = np.zeros_like(saved)
            maximizer[idx] = vectors[:, -1]
            for label, x in [('saved_charge_row_max', saved), ('centered_square_max', maximizer)]:
                f = state(x)
                h = conjugate(f)
                denom = float(jnp.vdot(m.w*h, f).real)
                rates = []
                for fraction, matrix in [(0., old), (1., new)]:
                    local = np.asarray(jnp.sum((m.w*h.conj()*damping(f, fraction)).real, axis=(0, 1, 2))).ravel()/denom
                    rates.append(local.sum())
                    np.testing.assert_allclose(rates[-1], x@matrix@x/denom, atol=2e-11)
                loss = -float(jnp.sum((m.w*kappa)[..., 1:-1, :, :] * jnp.diff(f, n=2, axis=3)**2))/denom
                if cut:
                    np.testing.assert_allclose(rates[-1], loss, atol=2e-11)
                if label == 'centered_square_max':
                    np.testing.assert_allclose(rates[-1], values[-1], atol=2e-11)
                writer.writerow([cut, label, *rates, local[[0, 1, -2, -1]].sum(), loss])


def track(branches):
    import branches as b
    from branches import c, p

    def columns(a):
        return sp.csr_matrix((p.pack(np.broadcast_to(a, p.shape)), (p.idx, p.s)), shape=(p.n, ns))

    off, field_off, *_ = c.spectral.assemble(m.pre_off)
    native = c.native - off
    diff = sp.diags([1., -2., 1.], [0, 1, 2], shape=(ns-2, ns))
    curvature = sp.kron(sp.eye(p.n//ns), diff, format='csr')
    mass = p.pack(np.broadcast_to(m.w, p.shape))
    weighted = p.pack(np.broadcast_to(m.w*kappa, p.shape)).reshape(-1, ns)[:, 1:-1].ravel()
    square = -sp.diags(1/mass) @ curvature.T @ sp.diags(weighted) @ curvature
    change = sp.diags(np.asarray(center).ravel()[p.s].astype(float)) @ (square-native)
    rho = columns(charge_weight).T
    response = columns(m.u)
    remove = np.asarray(center).ravel() / (np.asarray(polarization).ravel() + (rho@response).diagonal())
    shift = columns(m.pre['g2f_factor'])
    apar = c.C[ns:]
    b.transfer = lambda _: np.eye(3*ns)

    def configure(alpha):
        raw = native + alpha*change
        b.A = off + raw
        fields = field_off + sp.hstack([sp.csr_matrix((p.n, ns)), raw@shift], format='csr')
        b.B = sp.hstack([fields, -response@sp.diags(remove)], format='csr')
        charge = rho@raw
        b.C = sp.vstack([c.C, charge+(charge@shift)@apar], format='csr')

    rng = np.random.default_rng(3559)
    probe = rng.normal(size=p.n) + 1j*rng.normal(size=p.n)
    for a in (0., 1.):
        configure(a)
        direct_y = p.pack(direct(p.unpack(probe), a))
        error = np.linalg.norm(b.A@probe + b.B@(b.C@probe) - direct_y)/np.linalg.norm(direct_y)
        assert error < 2e-12, error

    for branch in branches:
        table = np.genfromtxt(previous/f'full-{branch}-{m.points}.csv', names=True, delimiter=',')
        start = complex(table[-1]['gamma'], table[-1]['omega'])
        configure(0.)
        # Check the baseline from two shifts. Strongly nonnormal fast modes
        # are more sensitive in eigenvalue than in the direct RHS residual.
        rate, x, _ = b.solve(0, start+.004+.002j, None)
        repeat, _, overlap = b.solve(0, start-.002+.004j, x)
        print(branch, 'baseline', rate, 'independent shift', repeat, 'overlap', overlap, flush=True)
        np.testing.assert_allclose([repeat, rate], start, rtol=0., atol=5e-5)
        assert overlap > .999
        alpha, step, slope, overlap = 0., .25, 0j, 1.
        with (out/f'{branch}-{m.points}.csv').open('w', buffering=1, newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(['fraction', 'gamma', 'omega', 'previous_overlap', 'relative_rhs_residual'])
            while True:
                y = p.pack(direct(p.unpack(x), alpha))
                err = np.linalg.norm(y-rate*x)/np.linalg.norm(rate*x)
                assert err < 2e-7, (rate, err)
                writer.writerow([alpha, rate.real, rate.imag, overlap, err])
                if alpha == 1.:
                    break
                while True:
                    target = min(1., alpha+step)
                    configure(target)
                    value, v, overlap = b.solve(0, rate+(target-alpha)*slope+.00002j, x)
                    if overlap > .97:
                        break
                    step *= .5
                    if step < 1.e-6:
                        raise RuntimeError((branch, alpha, overlap))
                slope = (value-rate)/(target-alpha)
                alpha, rate, x = target, value, v
                step = min(.25, step*1.5)


if sys.argv[4:] == ['work']:
    work_table()
elif sys.argv[4:5] == ['restart']:
    restart(sys.argv[5])
else:
    track(sys.argv[4:])
