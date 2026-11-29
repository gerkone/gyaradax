"""Continue case 3559 full kinetic modes from inverse-r damping to coupled ends.

Run with the archived branches.py driver on sys.path, from its grid directory.
Arguments are points per turn, the archived driver timestep, and branch name.
Add --particle-control to change only the incoming projector.
COUPLED_RESULTS names an existing output directory.
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh

import branches as b
from branches import c, p, m, ns
import jax
import jax.numpy as jnp
from scripts.issue201_charge_filter import make_charge_correction
from characteristic_refinement import Face, Grid, difference
from gyaradax.core.state import GKPre

branch = sys.argv[3]
particle_control = "--particle-control" in sys.argv[4:]
angle_probe = np.linspace(-70., 70., 512)
np.testing.assert_allclose(jnp.arctan(angle_probe), np.arctan(angle_probe), atol=1e-14, rtol=0)
face_grid = Grid(m.cfg.copy(), 13, faces=True)
faces = [Face(face_grid, 0, -1), Face(face_grid, -1, 1)]
grid = Grid(m.cfg.copy(), ns, export=m.cfg.run.data_dir)
ds = 1 / m.points
d, norm = difference(ns, ds, True)
vel = p.n // ns
A = grid.M * grid.U


def diag(values):
    return sp.diags(p.pack(grid.unpack(values)))


def column(values):
    return sp.csr_matrix((p.pack(grid.unpack(values)), (p.idx, p.s)), shape=(p.n, ns))


def repeated(matrix):
    return sp.kron(sp.eye(vel), matrix, format='csr')

D = repeated(d)
K = .5 * (diag(grid.U) @ D + diag(1/grid.M) @ D @ diag(A) - diag((d@A)/grid.M))
source = column(-grid.U * (d@grid.F) * grid.J)
# Isolate independent particle penalties in the velocity blocks. Compress
# only the dense two-field correction in mass-normalized face coordinates.
lifts, traces = [], []
for normal, face, i, edge in zip((-1, 1), faces, (0, -1), ([0, 1], [-1, -2])):
    trace = np.zeros((1, ns))
    trace[0, edge] = [1.5, -.5]
    # Trace output uses Grid's species-v-mu ordering.
    species, nv, nmu = p.shape[:3]
    order = np.arange(vel).reshape(species, nmu, nv).transpose(0, 2, 1).ravel()
    T = repeated(sp.csr_matrix(trace))[order]
    lift = diag(1/(ds*norm[:, None]*grid.M)) @ T.T
    particle = np.maximum(normal*face.A, 0)
    K += lift @ (sp.diags(normal*face.A/2-particle) @ T-normal/2*T @ diag(A))
    mass = np.sqrt(face_grid.M[i])
    scaled = face.from_h / mass
    correction = (scaled.T * np.maximum(face.speed, 0)) @ scaled - np.diag(particle/mass**2)
    values, vectors = eigh(correction)
    keep = abs(values) > 2e-13 * max(abs(values))
    factors = sp.csr_matrix(vectors[:, keep].T * mass)
    lifts.append(-lift @ factors.T @ sp.diags(values[keep]))
    traces.append(factors @ T)

L, R = sp.hstack(lifts, format='csr'), sp.vstack(traces, format='csr')
tab = dict(m.pre_off.items())
for name in ('s_upar_tab', 's_t7_tab'):
    tab[name] = jnp.zeros_like(tab[name])
other, fields, C, other_direct = c.spectral.assemble(GKPre(tab))
d2 = repeated(sp.diags([1., -2., 1.], [0, 1, 2], shape=(ns-2, ns)))
mass = norm[:, None]*grid.M
curvature_weight = p.pack(grid.unpack(mass*grid.kappa)).reshape(vel,ns)[:,1:-1].ravel()
scalar = -diag(1/(ds*mass)) @ d2.T @ sp.diags(curvature_weight) @ d2
rho = column(grid.M * grid.u).T.tocsr()
e = column(grid.u / np.sum(grid.M * grid.u**2, axis=1, keepdims=True))
r = grid.r.ravel()
scale = np.sqrt(r-1)
u, skin = column(grid.u), column(grid.skin)


def on_g(row):
    return row + (row @ skin) @ C[ns:]

rd = rho @ scalar
moment = on_g(sp.diags(1/r-1)@rd + sp.diags(scale/r)@(rd@e)@sp.diags(scale)@rho)
off, _, _, _ = c.spectral.assemble(m.pre_off)
native_moment = rho @ (c.native-off)
interior = np.asarray(m.pre['par_stencil_class']).ravel() == 2
old = -sp.diags(interior*(1-1/r)) @ on_g(native_moment-(native_moment@e)@rho)
inverse = make_charge_correction(m.geo, m.p, m.pre, inverse_r=True)

@jax.jit
def original(g):
    f, phi, apar = m.fields(g)
    return m.ops.linear_rhs(f, phi, m.geo, m.p, m.pre, apar=apar) + inverse(f)

field_h = sp.hstack([u, skin], format='csr')
new_A = other + K + scalar
new_fields = fields + K@field_h + sp.hstack([source, scalar@skin])
# Face moments act on h = g + skin*A_parallel + u*phi. The square acts
# on f = g + skin*A_parallel. Keep these two field lifts distinct.
new_R = R + (R@field_h)@C


def configure(a):
    b.A = (1-a)*c.native + a*new_A
    fields = (1 - a) * c.field + a * new_fields
    face_lift = (0 if particle_control else a) * L
    b.B = sp.hstack([fields, e, face_lift], format="csr")
    b.C = sp.vstack([C, (1-a)*old+a*moment, new_R], format='csr')
    b.transfer = lambda _: np.eye(b.C.shape[0])


def action(x):
    g = p.unpack(x)
    f, phi, _ = m.fields(g)
    f, phi = grid.pack(f), grid.pack(phi)
    h = f + grid.u*phi
    rhs = (A * (d @ h) + d @ (A * h) - (d @ A) * h) / (2 * grid.M)
    rhs -= grid.U * (d @ grid.F) * grid.J * phi
    for normal, face, edge in zip((-1, 1), faces, ([0, 1], [-1, -2])):
        t = np.array([1.5, -.5])
        hb = t@h[edge]
        penalty = np.maximum(normal*face.A, 0)*hb if particle_control else face.penalty(hb)
        lift = normal*(face.A*hb-t@(A*h)[edge])/2-penalty
        rhs[edge] += t[:,None]*lift/(ds*mass[edge])
    return p.pack(other_direct(g)+grid.unpack(rhs+grid.square(f,norm,ds)))


def run():
    configure(1)
    rng = np.random.default_rng(3559)
    probe = rng.normal(size=p.n) + 1j*rng.normal(size=p.n)
    exact = action(probe)
    assembled = b.A @ probe + b.B @ (b.C @ probe)
    assembly_error = np.linalg.norm(assembled - exact) / np.linalg.norm(exact)
    print('assembly relative error', assembly_error, 'face rank', L.shape[1], flush=True)
    assert assembly_error < 2e-11
    archive = b.root.parent
    if m.points == 64 and branch == 'slow':
        seed = np.load(archive/'issue201-energy-stable.a64ES6/additive-slow-64.npz')
        guess = complex(seed['eigenvalue'])
    else:
        seed = np.load(b.root/'bulk'/f'{branch}-{m.points}.npz')
        last = np.genfromtxt(archive/'issue201-inverse-r.uI1wSW'/f'{branch}-{m.points}.csv',
                             names=True, delimiter=',')[-1]
        guess = complex(last['gamma'], last['omega'])
    configure(0.)
    rate, x, overlap = b.solve(0, guess+.0001+.0002j, p.pack(seed['g']))
    assert overlap > .97
    a, step, slope, overlap = 0., .1, 0j, 1.  # First row defines the overlap reference.
    suffix = '-particle' if particle_control else ''
    path = Path(os.environ['COUPLED_RESULTS']) / f'{branch}-{m.points}{suffix}.csv'
    with path.open('w', buffering=1) as fp:
        writer = csv.writer(fp)
        writer.writerow('branch points blend gamma omega overlap residual'.split())
        while True:
            y = (1 - a) * p.pack(original(p.unpack(x))) + a * action(x)
            residual = np.linalg.norm(y-rate*x)/np.linalg.norm(rate*x)
            assert residual < 2e-8, residual
            writer.writerow([branch, m.points, a, rate.real, rate.imag, overlap, residual])
            print(a, rate, overlap, residual, flush=True)
            if a == 1:
                return
            while True:
                target = min(1., a+step)
                configure(target)
                shift = rate + (target - a) * slope + .0001 + .0002j
                lam, vec, overlap = b.solve(0, shift, x)
                if overlap > .975:
                    break
                step = (target-a)/2
                assert step > 1e-7
            slope = (lam-rate)/(target-a)
            a, rate, x = target, lam, vec
            if overlap > .99:
                step = min(.3,step*1.6)

if __name__ == '__main__':
    run()
