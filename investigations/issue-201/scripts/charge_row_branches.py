"""Continue the existing-charge correction on the archived open 3559 chain.

Run with the archive paths in the investigation notes. Arguments are points
per turn, time step (read by the archive), output directory, model, and branches.
"""
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import eigs

import branches as b
from branches import c, m, ns, p
from filtered import H, moment, unit, weight


def columns(values):
    packed = p.pack(np.broadcast_to(values, p.shape))
    return sp.csr_matrix((packed, (p.idx, p.s)), shape=(p.n, ns))


out = Path(sys.argv[3])
model = sys.argv[4]
rho = columns(weight).T
lift_charge = columns(unit)
off, *_ = c.spectral.assemble(m.pre_off)
charge_d = rho @ (c.native - off)
charge_d_charge = charge_d @ lift_charge
neutral = charge_d - charge_d_charge @ rho
# g -> f adds g2f_factor times A_parallel.
neutral = neutral + (neutral @ columns(m.pre['g2f_factor'])) @ c.C[ns:]
b.C = sp.vstack([c.C, neutral], format='csr')
b.B = sp.hstack([c.field, -lift_charge], format='csr')
mass = np.asarray(m.vol * m.pol).ravel()  # rho(f) = mass * phi
response = (rho @ columns(m.u)).diagonal()
remove = H.diagonal() * response / (response + mass)
charge_from_phi = charge_d_charge @ sp.diags(mass)


def transfer(alpha):
    matrix = la.block_diag(np.eye(2*ns), np.diag((1+min(0., alpha))*remove)).astype(complex)
    matrix[2*ns:, :ns] = max(0., alpha) * remove[:, None] * charge_from_phi.toarray()
    return matrix


b.transfer = transfer


@jax.jit
def direct(g, alpha):
    f, phi, _ = m.fields(g)
    source = f - (1 - jnp.maximum(0., alpha)) * unit * moment(f)
    correction = unit * moment(m.stencil(source, jnp.zeros_like(phi)))
    return m.rhs(g) - (1+jnp.minimum(0., alpha))*remove.reshape(ns, 1, 1) * correction


if model == 'full':
    solve = b.solve
    W = b.W

    def rhs(x, alpha):
        return p.pack(direct(p.unpack(x), alpha))

    def seed(x):
        return x
elif model == 'reduced':
    from reduce import maps
    lift, restrict, _ = maps(1)
    core = restrict @ c.native @ lift
    B, C = restrict @ b.B, b.C @ lift
    W = 1

    def solve(alpha, shift, x):
        matrix = core + B @ sp.csr_matrix(transfer(alpha)) @ C
        vals, vec = eigs(matrix.tocsc(), k=8, sigma=shift, v0=x, tol=1e-11)
        scores = abs(x.conj() @ vec) / np.linalg.norm(x)
        i = np.argmax(scores)
        return vals[i], vec[:, i], scores[i]

    def rhs(x, alpha):
        return restrict @ p.pack(direct(p.unpack(lift @ x), alpha))

    def seed(x):
        return restrict @ x
else:
    raise ValueError(model)

for branch in sys.argv[5:]:
    if model == 'reduced':
        # Follow the reduced native branch itself across the first intervention.
        # Its damped eigenvector can differ strongly from the projected full one.
        native = {'fast': Path(f'mode-{m.points}.npz'),
                  'slow': b.root.parent/'issue201-energy-stable.a64ES6'/f'slow-{m.points}-0.npz',
                  'second': b.root.parent/'issue201-packet-scan.qK5taU'/f'eig-{m.points}-second.npz'}
        state = np.load(native[branch])
        rate = complex(state['rate' if branch == 'second' else 'eigenvalue'])
        alpha = -1.
    else:
        archive = b.root.parent / 'issue201-inverse-r.uI1wSW'
        base = np.genfromtxt(archive/f'{branch}-{m.points}.csv', delimiter=',', names=True)[-1]
        rate = complex(base['gamma'], base['omega'])
        state = np.load(b.root/'bulk'/f'{branch}-{m.points}.npz')
        alpha = 0.
    x = seed(p.pack(state['g']))
    rate, x, overlap = solve(alpha, rate + .004 + .002j, x)
    if model == 'full':
        np.testing.assert_allclose(rate, complex(base['gamma'], base['omega']), atol=5e-6, rtol=0.)
    start = x.copy()
    step, slope = (.02 if alpha < 0 else .1), 0j
    with (out / f'{model}-{branch}-{m.points}.csv').open('w', buffering=1) as fp:
        w = csv.writer(fp)
        w.writerow('fraction gamma omega previous_overlap baseline_overlap direct_residual'.split())
        while True:
            err = np.linalg.norm(rhs(x, alpha)-rate*x)/np.linalg.norm(rate*x)
            assert err < 2e-7, (rate, err)
            w.writerow([alpha, rate.real, rate.imag, overlap, c.overlap(W*x, W*start), err])
            print(model, branch, alpha, rate, overlap, err, flush=True)
            if alpha == 1:
                break
            while True:
                target = min(0. if alpha < 0 else 1., alpha + step)
                val, y, overlap = solve(target, rate + (target-alpha)*slope + .00004j, x)
                if overlap > .97:
                    break
                step *= .5
                if step < 1e-7:
                    raise RuntimeError((branch, alpha, overlap))
            slope = (val-rate)/(target-alpha)
            x, rate, alpha = y, val, target
            if alpha == 0.:
                start = x.copy()
                slope, step = 0j, .1
            elif overlap > .995:
                step = min(.25, 1.6*step)

if model == 'reduced' and len(sys.argv) == 5:
    # The full spectrum is tractable at 3,072 amplitudes. Save the leading
    # states so a newly growing mode can be checked in the kinetic model.
    for alpha in (1., 0.):
        matrix = core + B @ sp.csr_matrix(transfer(alpha)) @ C
        rates, states = la.eig(matrix.toarray(), overwrite_a=True)
        order = np.argsort(-rates.real)
        np.savetxt(out/f'spectrum-{alpha:g}.csv',
                   np.c_[rates.real[order], rates.imag[order]], delimiter=',',
                   header='gamma,omega', comments='')
        for i in order[:3]:
            x = states[:, i]
            err = np.linalg.norm(rhs(x, alpha)-rates[i]*x)/np.linalg.norm(rates[i]*x)
            assert err < 2e-7, err
            print('leading', alpha, rates[i], err, flush=True)
        np.savez_compressed(out/f'leading-{alpha:g}.npz', eigenvalue=rates[order[:3]],
                            g=np.stack([p.unpack(lift @ states[:, i]) for i in order[:3]]))
