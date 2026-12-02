"""Restart the 3559 checkpoint with characteristic curvature on its exported grid.

Arguments as for centered_square_3559.py, followed by f or h, weighted or raw,
and the last sample time. Append rk4 to explicitly resolve the stiff h/raw layer.
"""
import csv
import sys

import jax
import jax.numpy as jnp
from jax.experimental.sparse import CSR
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates

from centered_square_3559 import center, charge_weight, follow_restart, kappa, m, out, polarization
from centered_square import inverse_weight


def characteristic_curvature(shape, ds, dv, stream, mirror, drift):
    """Two equal-time pullbacks along U∂s + V∂v - iω, minus twice the identity."""
    nv, ns = shape
    origin = np.indices(shape, dtype=float)
    identity = np.arange(nv*ns).reshape(shape)
    rates = np.broadcast_arrays(mirror/dv, stream/ds, drift)
    tau = 1 / np.maximum(abs(rates[0]), abs(rates[1]))
    rows, cols, weights = [identity.ravel()], [identity.ravel()], [np.full(nv*ns, -2.)]
    valid = np.ones(shape, bool)
    for sign in (-1, 1):
        nodes = origin.copy()
        phase = np.zeros(shape)
        dt = sign*tau/8
        # Midpoint quadrature in time through the mirror turn. Geometry is
        # linearly sampled from the deck, including its nonperiodic drift.
        for _ in range(8):
            start = np.array([map_coordinates(c, nodes, order=1, mode='nearest') for c in rates[:2]])
            mid = nodes + .5*dt*start
            change = [map_coordinates(c, mid, order=1, mode='nearest') for c in rates]
            nodes += dt*np.array(change[:2])
            phase += dt*change[2]
            for a, end in zip(nodes, shape):
                valid &= (a >= -1e-12) & (a <= end-1+1e-12)
        v, s = (np.clip(a, 0, end-1) for a, end in zip(nodes, shape))
        iv, ix = np.minimum(v.astype(int), nv-2), np.minimum(s.astype(int), ns-2)
        for j in (0, 1):
            for k in (0, 1):
                wv = 1 - abs(v - iv - j)
                ws = 1 - abs(s - ix - k)
                rows.append(identity.ravel())
                cols.append(identity[iv+j, ix+k].ravel())
                weights.append((wv*ws*np.exp(-1j*phase)).ravel())
    matrix = sparse.coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(nv*ns, nv*ns)).tocsr()
    matrix = sparse.diags(valid.ravel().astype(float)) @ matrix
    matrix.eliminate_zeros()
    return matrix


def build_square():
    fm = np.asarray(m.pre['fmaxwl'])
    nsp, nv, nm, ns = m.initial('checkpoint').shape[:4]
    shape = nsp, nv, nm, ns, 1, 1

    def blocks(a):
        return np.broadcast_to(a, shape)[..., 0, 0].transpose(0, 2, 1, 3)

    # On a straight orbit these are exactly the three phase-shifted samples
    # of the transit-grid curvature. Test the drift sign and Nyquist response.
    uniform = np.ones((nv, ns))
    slab = characteristic_curvature((nv, ns), 1., 1., uniform, 0*uniform, .25*uniform)
    for k in (.25, .75, np.pi+.25):
        wave = uniform*np.exp(1j*k*np.arange(ns))
        value = (slab@wave.ravel()).reshape(nv, ns)
        np.testing.assert_allclose(value[:, 1:-1], (2*np.cos(k-.25)-2)*wave[:, 1:-1], atol=2e-13)
    stream, mirror = (blocks(m.pre[k]) for k in ('upar', 'utrap'))
    drift = blocks(m.pre['drift_x']*m.pre['kx_b'] + m.pre['drift_y']*m.pre['ky_b'])
    mass = blocks(m.w*fm**2)
    strength = blocks(kappa)
    matrices = []
    for sp in range(nsp):
        for mu in range(nm):
            b = characteristic_curvature((nv, ns), float(m.pre['sgr_dist']), float(m.pre['dvp']),
                                         stream[sp, mu], mirror[sp, mu], drift[sp, mu])
            matrices.append(sparse.diags(np.sqrt((mass*strength)[sp, mu].ravel())) @ b)
    b = sparse.block_diag(matrices, format='csr')
    rng = np.random.default_rng(3559)
    z = rng.normal(size=b.shape[1]) + 1j*rng.normal(size=b.shape[1])
    square = -(b.conj().T @ b).tocsr()
    np.testing.assert_allclose(np.vdot(z, square@z), -np.linalg.norm(b@z)**2, rtol=2e-14)
    square.sort_indices()
    operator = CSR(tuple(map(jnp.asarray, (square.data, square.indices, square.indptr))), shape=square.shape)

    def apply(x):
        y = (x/fm).transpose(0, 2, 1, 3, 4, 5).ravel()
        result = (operator @ y).reshape(nsp, nm, nv, ns).transpose(0, 2, 1, 3)[..., None, None]
        return result/(m.w*fm)

    probe = jnp.asarray(z.reshape(nsp, nm, nv, ns).transpose(0, 2, 1, 3)[..., None, None]*fm)
    measured = jnp.vdot(m.w*probe, apply(probe))
    np.testing.assert_allclose(measured, -np.linalg.norm(b@z)**2, rtol=2e-13)
    return apply


def stiff_stepper(square, explicit, g, phi_shape):
    """Treat the potential-dependent part of raw h damping implicitly."""
    def lift(phi):
        return jnp.where(center, square(m.u*phi), 0.)

    def project(g):
        return m.fields(g)[1]

    ns = int(np.prod(phi_shape))
    columns = [np.asarray(project(lift(e.reshape(phi_shape)))).ravel()
               for e in np.eye(ns, dtype=complex)]
    small = np.column_stack(columns)
    substeps = (1, 2, 3)
    inverses = {n: jnp.asarray(np.linalg.inv(np.eye(ns)-m.dt/n*small)) for n in substeps}

    def euler(x, n):
        dt = m.dt/n
        r = x + dt*explicit(x)
        implicit_phi = (inverses[n] @ project(r).ravel()).reshape(phi_shape)
        return r + dt*lift(implicit_phi)

    def stepper(x):
        # Third-order extrapolation of semi-implicit Euler with 1, 2,
        # and 3 equal substeps. Each substep damps the stiff field layer.
        y1 = euler(x, 1)
        y2 = euler(euler(x, 2), 2)
        y3 = euler(euler(euler(x, 3), 3), 3)
        return .5*y1 - 4*y2 + 4.5*y3

    check = euler(g, 1)
    np.testing.assert_allclose(np.asarray(check-m.dt*lift(project(check))),
                               np.asarray(g+m.dt*explicit(g)), atol=1e-10, rtol=2e-10)
    return stepper


def run(variable, weighting, stop, explicit_check=False):
    if variable not in ('f', 'h') or weighting not in ('weighted', 'raw') or m.points != 32:
        raise ValueError('expected 32-point 3559 checkpoint, f/h, weighted/raw')
    times = (0, .01, .1, .5, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256)
    if stop not in times[1:]:
        raise ValueError('unsupported stopping time')
    square = build_square()

    def terms(g, variable):
        f, phi, apar = m.fields(g)
        d = square(f if variable == 'f' else f+m.u*phi)
        if weighting == 'weighted':
            d = inverse_weight(d, m.u, charge_weight, polarization)
        ends = m.stencil(f, jnp.zeros_like(phi))
        physical = m.ops_off.linear_rhs(f, phi, m.geo, m.off, m.pre_off, apar=apar)
        return physical, jnp.where(center, d, ends)

    @jax.jit
    def rhs(g):
        physical, d = terms(g, variable)
        return physical + d

    def energy_derivative(f, phi, apar, gdot):
        df, dphi, da = m.fields(gdot)
        return (jnp.vdot(m.w*f, df).real + jnp.vdot(m.vol*m.pol*phi.ravel(), dphi.ravel()).real
                + jnp.vdot(m.vol*m.mag*apar.ravel(), da.ravel()).real)

    g = m.initial('checkpoint')
    f, phi, apar = m.fields(g)
    norm = energy_derivative(f, phi, apar, g)
    physical, d = terms(g, variable)
    kinetic = jnp.vdot(m.w*f, d).real/norm
    electric = jnp.vdot(phi, m.charge(d)).real/norm
    other = energy_derivative(f, phi, apar, physical)/norm
    total = energy_derivative(f, phi, apar, rhs(g))/norm
    np.testing.assert_allclose(kinetic + electric + other, total, atol=1e-10, rtol=0)
    model = f'orbit-{variable}-{weighting}'
    with (out/f'work-{model}-{m.dt:g}.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['model','kinetic','electric','other','total'])
        writer.writerow([model, *map(float, (kinetic,electric,other,total))])

    stepper = None
    if (variable, weighting) == ('h', 'raw') and not explicit_check:
        # The stiff part E P has rank at most ns. P is the electrostatic
        # field solve. Invert I - dt E P through the small field matrix.
        def explicit(g):
            physical, d = terms(g, 'f')
            return physical + d

        stepper = stiff_stepper(square, explicit, g, phi.shape)

    follow_restart(model, rhs, [t for t in times if t <= stop], stepper=stepper)


if __name__ == '__main__':
    if sys.argv[7:] not in ([], ['rk4']):
        raise ValueError('unexpected integrator override')
    run(sys.argv[4], sys.argv[5], float(sys.argv[6]), bool(sys.argv[7:]))
