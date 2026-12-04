"""Local constant-curvature, zero-gradient, zero-FLR pitch-scattering experiment.

Run from the root with JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python investigations/issue-201/scripts/collision_drift_mode.py
"""
import argparse
import csv
import sys

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

from collision_packed import packed_coefficients
from gyaradax.core.params import GKParams
from gyaradax.geometry import compute_geometry
from gyaradax.operators import collisions as col


def evolve_pair_member(base, field, density, susceptibility, initial, dt, writer, case):
    """Advance the full linear equation by implicit midpoint in collision-time units."""
    half = dt / 2
    lu = splu((sparse.eye(base.shape[0], format="csc") - half * base).tocsc())
    response = lu.solve(half * field)
    denominator = 1 - density @ response
    state = initial.copy()
    for step in range(30000 // dt + 1):
        if step * dt % 1000 == 0:
            norm = np.sqrt(np.vdot(state, state).real + susceptibility * abs(density @ state)**2)
            writer.writerow((*case, dt, step * dt, norm))
        if step * dt < 30000:
            mid = lu.solve(state)
            mid += response * ((density @ mid) / denominator)
            state = 2 * mid - state


def measure(n, writer, drift_scale, trace=None):
    m = n // 2
    g = compute_geometry(q=1., shat=.01, eps=1e-6, ns=8, nkx=1, nky=1, nvpar=n,
                         nmu=m, vpar_max=4., kxmax=0., krhomax=0., Rref=1.)
    g["bn"] = g["bn"][:1]
    b = float(g["bn"][0])
    x = np.asarray(g["vpgr"])[:, None]
    r2 = 2 * b * np.asarray(g["mugr"])[None, :]
    fm = np.exp(-x**2-r2) / np.pi**1.5
    w = b * np.outer(g["intvp"], g["intmu"])
    to_f = np.sqrt(fm/w).ravel()
    density = np.sqrt(fm*w).ravel()
    density /= np.linalg.norm(density)
    drift = (drift_scale * (x**2 + r2/2)).ravel()
    susceptibility = 10.
    field = -1j * susceptibility * drift * density
    nu = .05
    p = GKParams(adiabatic_electrons=True, collisions=True, coll_freq_override=True,
                 coll_freq=nu, coll_mass_conserve=True, coll_pitch_angle=True,
                 coll_en_scatter=False, coll_friction=False, coll_mom_conservation=False,
                 coll_ene_conservation=False)
    grid = np.arange(n*m).reshape(n,m)
    for label, coeff in (("native",col._gkw_collision_coefficients(g,p)),
                         ("repaired",packed_coefficients(g,p))):
        rows, cols, vals = [], [], []
        for stencil, (di,dj) in zip(np.asarray(coeff["coll_stencil"])[...,0], col._SHIFTS, strict=True):
            i, j = np.indices((n,m))
            ok = (i+di>=0)&(i+di<n)&(j+dj>=0)&(j+dj<m)
            row, column = grid[ok], grid[i[ok]+di,j[ok]+dj]
            rows.append(row)
            cols.append(column)
            vals.append(stencil[ok]*to_f[column]/to_f[row]/nu)
        collision = sparse.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                                      shape=(n*m,n*m)).tocsc()
        base = collision - 1j*sparse.diags(drift)
        def action(v):
            return base@v + field*(density@v)
        # Search near the coarse-grid collective oscillation, independently on each grid.
        shift = drift_scale * (.01 - 10.5j)
        lu = splu((base-shift*sparse.eye(n*m)).tocsc())
        response = lu.solve(field)
        def inverse(v):
            y = lu.solve(v)
            return y - response*((density@y)/(1+density@response))
        if n == 16:
            values, vectors = linalg.eig(base.toarray()+np.outer(field,density))
        else:
            shape = base.shape
            values, vectors = eigs(LinearOperator(shape,matvec=action,dtype=complex),
                                   k=12,sigma=shift,OPinv=LinearOperator(shape,matvec=inverse,dtype=complex),
                                   v0=np.random.default_rng(201).normal(size=n*m))
        # Select the density-carrying mode among the sampled eigenpairs.
        idx = np.argmax(abs(density@vectors))
        z, v = values[idx], vectors[:,idx]
        gv = v + susceptibility*density*(density@v)
        energy = np.vdot(v,gv).real
        f = (v*to_f).reshape(n,m,1,1,1)
        cv = np.asarray(col.velocity_collision_term(f,p,coeff)).ravel()/to_f/nu
        dv = -1j*drift*gv
        residual = np.linalg.norm(cv+dv-z*v)/np.linalg.norm(z*v)
        # Independently evolve the coarse mode for 256 collision times.
        norm_ratio = ""
        if n == 16:
            duration = 256.
            evolved = linalg.expm(duration*(base.toarray()+np.outer(field,density))) @ v
            norm_ratio = np.sqrt((np.vdot(evolved,evolved).real
                                  + susceptibility*abs(density@evolved)**2)/energy)
            assert abs(norm_ratio - np.exp(duration*z.real)) < 1e-8
        writer.writerow((n,m,drift_scale,label,z.real,z.imag,np.vdot(v,cv).real/energy,
                         np.vdot(gv-v,cv).real/energy,np.vdot(gv,dv).real/energy,
                         residual,abs(density@v),norm_ratio))
        assert residual < 1e-7
        if trace is not None:
            if label == "native":
                initial = v / np.sqrt(energy)
            for dt in (20, 10):
                evolve_pair_member(base, field, density, susceptibility, initial, dt,
                                   trace, (n, m, drift_scale, label))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--drift-scale", type=float, default=.001,
                        help="magnetic drift coefficient in units of collision frequency")
    parser.add_argument("--trace", type=argparse.FileType("w"),
                        help="write paired time histories launched from the normalized native mode")
    args = parser.parse_args()
    trace = None
    if args.trace:
        trace = csv.writer(args.trace, lineterminator="\n")
        trace.writerow(("nv", "nmu", "drift_scale_over_nu", "stencil", "nu_dt", "nu_t", "norm"))
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(("nv","nmu","drift_scale_over_nu","stencil","gamma_over_nu","imag_over_nu","collision_kinetic",
                     "collision_field","drift_total","relative_eigen_residual","density_overlap","norm_ratio_nut256"))
    for resolution in args.nv:
        measure(resolution,output,args.drift_scale,trace)
